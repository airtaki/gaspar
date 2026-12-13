"""9a. fázis: egy tanított modell exportálása a böngészős (TypeScript) változathoz.

Mit csinál?
  A checkpointból (checkpoints/<név>/best.pt) a web/public/models/<név>/ mappába ír:
    manifest.json     – a konfiguráció, a tokenizáló, és hogy melyik súlymátrix hol van a weights.bin-ben
    weights.bin       – az összes súly egymás után, float32-ben (little-endian), a manifest sorrendjében
    test.json         – próbaadatok a TypeScript-változat ellenőrzéséhez (lásd lent)
    test_logits.bin   – a PyTorch által számolt logitok a próbabemenetre (float32)
    test_attention.bin – a figyelemsúlyok a próbabemenet utolsó pozíciójára, rétegenként és fejenként
                         ([n_layer × n_head × 64], float32) – az élő figyelemtérkép ellenőrzéséhez

A web/public/models/index.json az összes exportált modell listája (a felület modellválasztójához).

Az ellenőrzés (web/test/): a TypeScript-modellnek ugyanarra a bemenetre ugyanazokat a logitokat kell adnia
(kerekítési eltéréssel), és mohó dekódolással (T = 0, mindig a legvalószínűbb token) ugyanazt a szöveget
kell generálnia, mint a Pythonnak. A tokenizálót a modell saját validációs adatán (val.txt ↔ val.bin) ellenőrizzük.

Futtatás:
  uv run scripts/15_export_web.py --name steps10k
  uv run scripts/15_export_web.py --name bpe512
"""

import argparse
import json
from dataclasses import asdict

import numpy as np
import torch

from gaspar.checkpoint import checkpoint_path, load_model
from gaspar.data import ROOT, data_dir, data_meta, load_tokens

OUT_DIR = ROOT / "web" / "public" / "models"
TEST_INPUT_LEN = 64  # ennyi token a logit-összevetéshez
GREEDY_PROMPT = "És monda Isten:"
GREEDY_TOKENS = 60


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="a futás neve (checkpoints/<név>/best.pt)")
    args = parser.parse_args()

    # A PyTorch-referencia a CPU-n, float32-ben számol: így a legközelebb van ahhoz, amit a JS csinál.
    model, tok, meta = load_model(args.name, "cpu")
    if tok.type not in ("char", "bpe"):
        raise SystemExit(f"A böngészős változat a karakter- és a BPE-tokenizálót ismeri, ezt nem: {tok.type}")
    ckpt_args = torch.load(checkpoint_path(args.name), map_location="cpu")["args"]
    out = OUT_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)

    # 1. Súlyok: a state_dict sorrendjében, egymás után. A súlymegosztásnál ugyanaz a tenzor kétszer
    #    szerepelne – csak egyszer írjuk ki, a manifest a második nevet az elsőre irányítja.
    tensors, seen, offset = [], {}, 0
    with (out / "weights.bin").open("wb") as f:
        for name, t in model.state_dict().items():
            key = t.data_ptr()
            if key in seen:
                tensors.append({"name": name, "shape": list(t.shape), "same_as": seen[key]})
                continue
            arr = t.detach().cpu().numpy().astype("<f4")
            f.write(arr.tobytes())
            tensors.append({"name": name, "shape": list(t.shape), "offset": offset, "length": arr.size})
            seen[key] = name
            offset += arr.size

    summary_path = ROOT / "checkpoints" / args.name / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    manifest = {
        "name": args.name,
        "config": asdict(model.cfg),
        "params": model.num_params(),
        "tokenizer": tok.to_dict(),
        "dtype": "float32",
        "tensors": tensors,
        "step": meta.get("step"),
        "val_char": summary.get("val_char", summary.get("val")),
        "val_sliding_char": summary.get("val_sliding_char", summary.get("val_sliding")),
        "data_dir": ckpt_args.get("data_dir") or "data/prepared",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    # 2. Próbaadatok: logitok egy valódi szövegrészletre, és egy mohó generálás.
    directory = manifest["data_dir"]
    val = load_tokens("val", directory)
    x = val[:TEST_INPUT_LEN].unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(x)
    logits[0].numpy().astype("<f4").tofile(out / "test_logits.bin")

    # A figyelemsúlyok: a beépített figyelőfüggvény (sdpa) nem adja vissza őket, ezért erre a futásra
    # a kézzel írt változatra kapcsolunk (5. fázis: a kettő ugyanazt számolja), amely eltárolja a súlyokat.
    for block in model.blocks:
        block.attn.attention = "manual"
    with torch.no_grad():
        model(x)
    attention = torch.stack([block.attn.last_attention[0, :, -1, :] for block in model.blocks])  # (L, nh, T)
    attention.numpy().astype("<f4").tofile(out / "test_attention.bin")

    prompt_ids = tok.encode(GREEDY_PROMPT)
    with torch.no_grad():
        generated = model.generate(torch.tensor([prompt_ids]), GREEDY_TOKENS, temperature=0.0)[0].tolist()
    test = {
        "input_ids": x[0].tolist(),
        "logits_shape": [TEST_INPUT_LEN, model.cfg.vocab_size],
        "attention_shape": list(attention.shape),
        "greedy": {"prompt": GREEDY_PROMPT, "prompt_ids": prompt_ids,
                   "output_ids": generated[len(prompt_ids):], "text": tok.decode(generated)},
        "val_text": str((data_dir(data_meta(directory).get("source", directory)) / "val.txt").relative_to(ROOT)),
        "val_bin": str((data_dir(directory) / "val.bin").relative_to(ROOT)),
        "val_dtype": data_meta(directory).get("token_dtype", "uint8"),
    }
    (out / "test.json").write_text(json.dumps(test, ensure_ascii=False), encoding="utf-8")

    # A böngészős felület modellválasztója ebből a listából dolgozik.
    index = []
    for path in sorted(OUT_DIR.glob("*/manifest.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        index.append({"name": m["name"], "tokenizer": m["tokenizer"]["type"], "vocab_size": m["config"]["vocab_size"],
                      "params": m["params"], "val_sliding_char": m.get("val_sliding_char")})
    (OUT_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")

    size = (out / "weights.bin").stat().st_size
    print(f"{args.name}: {model.num_params():,} paraméter, {tok.type} tokenizáló ({tok.vocab_size} token)")
    print(f"  → {out.relative_to(ROOT)}/  (weights.bin {size / 1e6:.1f} MB, {len(tensors)} tenzor)")
    print(f"  mohó minta (T = 0): {test['greedy']['text']!r}")


if __name__ == "__main__":
    main()
