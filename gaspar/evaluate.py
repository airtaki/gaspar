"""Pontos, determinisztikus kiértékelés – a kísérletek összehasonlításához.

A tanítás közbeni „val loss” 100 véletlen adagból becsült, ezért zajos. Itt a szöveget
egymást nem átfedő, block_size hosszú ablakokra vágjuk, és mindegyiken kiszámoljuk a loss-t;
így minden futás pontosan ugyanazokon a karaktereken, ugyanabban a kontextusban mérődik.

Egy ablakon belül az első karakter még szinte semmit nem lát a múltból, az utolsó a teljes
kontextust. A pozíció szerinti loss megmutatja, meddig javul a jóslás a hosszabb előzménnyel.

Csúszóablakos kiértékelés (evaluate_sliding): az ablakok block_size/8 lépésenként csúsznak, és minden
ablakból csak a még nem mért utolsó karaktereket számoljuk. Így (az első ablakot kivéve) minden karakter
legalább a kontextus 7/8-át látja előzményként – ez a „mennyire jó a modell, ha teljes előzménye van”
mérőszáma, és ezzel vethetők össze a különböző kontextushosszú modellek (6. csoport).
Versszöveg-maszkkal (val_verse_mask.bin) csak a versek szövegének karakterein mérünk: így az A, B és C
forma ugyanazokon a karaktereken hasonlítható össze (8. csoport).

Loss karakterenként (8. fázis): ha egy token több karakter (szótag, BPE), a tokenenkénti loss nem vethető
össze a karakterszintűvel – egy BPE-token egyszerre 2–3 karaktert jósol. Ezért a mért tokenek loss-át
összeadjuk, és elosztjuk az általuk lefedett karakterek számával (lengths: tokenazonosító → karakterszám).
Karakterszintű tokenizálónál a kettő ugyanaz.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from gaspar.checkpoint import load_model
from gaspar.data import data_dir, load_tokens
from gaspar.tokenizer import token_lengths


@torch.no_grad()
def evaluate(model, data: torch.Tensor, device: str, temps=(1.0,), max_windows: int | None = None,
             batch_size: int = 64, lengths: torch.Tensor | None = None) -> dict:
    """Visszaadja: {"loss": {T: átlagos loss}, "by_position": [átlagos loss a 0..block_size-1. pozíción] (T = 1),
    "per_char": loss karakterenként (T = 1; lengths nélkül = loss)}.

    max_windows: ha megadjuk, ennyi ablakot veszünk, egyenletesen szétszórva a teljes szövegen
    (a 3,5 milliós tanítószövegen így gyorsabb).
    """
    was_training = model.training
    model.eval()
    T = model.cfg.block_size
    n_all = (len(data) - 1) // T
    n_windows = n_all if max_windows is None else min(max_windows, n_all)
    stride = (len(data) - 1) // n_windows
    starts = torch.arange(n_windows) * stride
    totals = {t: 0.0 for t in temps}
    by_position = torch.zeros(T)
    chars = 0
    for i in range(0, n_windows, batch_size):
        s = starts[i : i + batch_size]
        x = torch.stack([data[j : j + T] for j in s]).to(device)
        y = torch.stack([data[j + 1 : j + T + 1] for j in s]).to(device)
        logits, _ = model(x)
        chars += int(lengths[y.cpu()].sum()) if lengths is not None else y.numel()
        for t in temps:
            loss = F.cross_entropy((logits / t).transpose(1, 2), y, reduction="none")  # (B, T)
            totals[t] += loss.sum().item()
            if t == 1.0:
                by_position += loss.sum(dim=0).cpu()
    model.train(was_training)
    count = n_windows * T
    return {"loss": {t: totals[t] / count for t in temps}, "by_position": (by_position / n_windows).tolist(),
            "per_char": totals[temps[0]] / chars if temps[0] == 1.0 else None}


@torch.no_grad()
def evaluate_sliding(model, data: torch.Tensor, device: str, mask: torch.Tensor | None = None,
                     stride: int | None = None, batch_size: int = 64, lengths: torch.Tensor | None = None) -> dict:
    """Csúszóablakos loss: minden karaktert pontosan egyszer mérünk, (majdnem) teljes előzménnyel.

    mask: bool tenzor a szöveg hosszában; ha megadjuk, a "masked" kulcs alatt a csak ott mért loss is szerepel.
    Visszaadja: {"loss": ..., "masked": ... vagy None, "stride": ..., "min_context": ...}.
    """
    was_training = model.training
    model.eval()
    T = model.cfg.block_size
    stride = stride or max(1, T // 8)
    last = len(data) - 1  # a megjósolandó karakterek az 1..last pozíciókon vannak
    # (ablak kezdete, az ablakon belül innentől mérünk) párok; az első ablakot teljesen mérjük.
    windows, scored = [(0, 0)], T
    while scored < last:
        start = min(scored + stride, last) - T
        windows.append((start, scored - start))
        scored = start + T
    total = total_mask = 0.0
    count = count_mask = chars = 0
    cols = torch.arange(T)
    for i in range(0, len(windows), batch_size):
        batch = windows[i : i + batch_size]
        x = torch.stack([data[s : s + T] for s, _ in batch]).to(device)
        y = torch.stack([data[s + 1 : s + T + 1] for s, _ in batch]).to(device)
        weight = torch.stack([cols >= j0 for _, j0 in batch])  # (B, T): melyik pozíciót mérjük
        logits, _ = model(x)
        loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").cpu()  # (B, T)
        total += loss[weight].sum().item()
        count += int(weight.sum())
        chars += int(lengths[y.cpu()[weight]].sum()) if lengths is not None else int(weight.sum())
        if mask is not None:
            w = weight & torch.stack([mask[s + 1 : s + T + 1] for s, _ in batch])
            total_mask += loss[w].sum().item()
            count_mask += int(w.sum())
    model.train(was_training)
    assert count == last, (count, last)  # minden karaktert pontosan egyszer mértünk
    return {"loss": total / count, "masked": total_mask / count_mask if mask is not None else None,
            "stride": stride, "min_context": T - stride, "per_char": total / chars}


def load_verse_mask(directory: str | None) -> torch.Tensor | None:
    """A validációs szöveg versszöveg-maszkja, ha az adatmappában van ilyen (02_prepare.py írja)."""
    path = data_dir(directory) / "val_verse_mask.bin"
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).bool() if path.exists() else None


def summarize_run(run_dir: Path, device: str, extra: dict | None = None) -> dict:
    """A futás legjobb checkpointjának pontos kiértékelése → run_dir/summary.json.

    val: a teljes validációs szöveg; train: 1600 ablak (≈ 410 ezer karakter, a val méretével azonos).
    """
    model, tok, meta = load_model(run_dir / "best.pt", device)
    lengths = torch.tensor(token_lengths(tok))
    ckpt_args = torch.load(run_dir / "best.pt", map_location="cpu")["args"]
    # A futás a saját adatmappáján értékelődik (a régi checkpointokban nincs data_dir → data/prepared).
    # Kisebb tanítószövegnél a train-loss a saját, kisebb tanítószövegén mér: így a rés a túltanulást mutatja.
    directory = ckpt_args.get("data_dir")
    val_tokens = load_tokens("val", directory)
    val = evaluate(model, val_tokens, device, lengths=lengths)
    train = evaluate(model, load_tokens("train", directory), device, max_windows=1600, lengths=lengths)
    mask = load_verse_mask(directory)
    if mask is not None and len(mask) != len(val_tokens):
        raise SystemExit(f"A versszöveg-maszk hossza ({len(mask)}) eltér a val.bin-étől ({len(val_tokens)}).")
    sliding = evaluate_sliding(model, val_tokens, device, mask=mask, lengths=lengths)
    log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line.strip()]
    summary = {
        "name": run_dir.name,
        "args": ckpt_args,
        "config": {k: getattr(model.cfg, k) for k in vars(model.cfg)},
        "params": model.num_params(),
        "best_step": meta.get("step"),
        "val_estimate": meta.get("val_loss"),
        "val": val["loss"][1.0],
        "val_bits": val["loss"][1.0] / math.log(2),
        "train": train["loss"][1.0],
        "gap": val["loss"][1.0] - train["loss"][1.0],
        "minutes": log[-1]["minutes"] if log else None,
        "val_sliding": sliding["loss"],
        "val_verse": sliding["masked"],
        "sliding_min_context": sliding["min_context"],
        # Karakterenként (nat/karakter): a különböző tokenizálók csak így vethetők össze.
        "tokenizer": tok.type,
        "vocab_size": tok.vocab_size,
        "chars_per_token": float(lengths[val_tokens[1:]].float().mean()),
        "val_char": val["per_char"],
        "train_char": train["per_char"],
        "gap_char": val["per_char"] - train["per_char"],
        "val_sliding_char": sliding["per_char"],
        "val_by_position": val["by_position"],
        "train_by_position": train["by_position"],
        **(extra or {}),
    }
    # Újraösszesítéskor a korábbi, itt nem számolt mezők (pl. tanítási idő) megmaradnak.
    path = run_dir / "summary.json"
    if path.exists():
        summary = {**json.loads(path.read_text(encoding="utf-8")), **summary}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
