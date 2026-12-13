"""6. fázis: mérések a generálásról – nem csak szemrevételezés.

Négy rész (alapból mind lefut, a --parts kapcsolóval válogatható):
  calib   Kalibráció: a val (és a train) loss különböző temperature mellett. Ha a modell jól
          kalibrált, a minimum T ≈ 1-nél van: a kisebb T nem jobb jóslás, csak egy döntés.
  memo    Bemagolás:
            a) a szabadon generált szöveg mekkora darabjai vannak meg szó szerint a tanítószövegben,
               összevetve azzal, amennyi egy valódi, de nem tanult (validációs) szövegnél „magától” egyezik;
            b) egy vers elejét megadva szó szerint folytatja-e a modell – tanító és validációs fejezetekből.
  struct  Szerkezet: helyes sorrendben jönnek-e a versszámok, és létező könyvnevet ír-e a fejezetcímekbe.
  speed   Sebesség: karakter/másodperc generáláskor, CPU-n és GPU-n, 1 és 32 párhuzamos sorozattal.

  uv run scripts/11_sampling_analysis.py --name gpt10m
"""

import argparse
import json
import math
import random
import re
import time

import torch
import torch.nn.functional as F

from gaspar.checkpoint import load_model
from gaspar.data import PREPARED_DIR, ROOT, load_tokens, pick_device

VERSE_RE = re.compile(r"^(\d+) ")
HEADER_RE = re.compile(r"^(.+) (\d+)\. rész$")


# ---------------------------------------------------------------------------
# 1. Kalibráció
# ---------------------------------------------------------------------------
@torch.no_grad()
def loss_by_temperature(model, data: torch.Tensor, temps, device, max_windows=1600, batch_size=64):
    """Átlagos loss egymást nem átfedő, block_size hosszú ablakokon, minden temperature-re.

    A logitokat egyszer számoljuk ki, és csak a T-vel való osztás változik.
    """
    T = model.cfg.block_size
    n_windows = min(max_windows, (len(data) - 1) // T)
    stride = (len(data) - 1) // n_windows  # egyenletesen szétszórva a teljes szövegen
    starts = torch.arange(n_windows) * stride
    totals = {t: 0.0 for t in temps}
    count = 0
    for i in range(0, n_windows, batch_size):
        s = starts[i : i + batch_size]
        x = torch.stack([data[j : j + T] for j in s]).to(device)
        y = torch.stack([data[j + 1 : j + T + 1] for j in s]).to(device)
        logits, _ = model(x)
        flat, target = logits.view(-1, logits.size(-1)), y.view(-1)
        for t in temps:
            totals[t] += F.cross_entropy(flat / t, target, reduction="sum").item()
        count += target.numel()
    return {t: totals[t] / count for t in temps}


def part_calibration(model, device):
    temps = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7]
    print("1. KALIBRÁCIÓ – loss a logitok T-vel való osztása után\n")
    val = loss_by_temperature(model, load_tokens("val"), temps, device)
    train = loss_by_temperature(model, load_tokens("train"), temps, device)
    print(f"{'T':>6}  {'val loss':>9}  {'bit/kar.':>8}  {'train loss':>10}")
    for t in temps:
        mark = "  ← val minimum" if val[t] == min(val.values()) else ""
        print(f"{t:>6g}  {val[t]:9.4f}  {val[t] / math.log(2):8.3f}  {train[t]:10.4f}{mark}")
    best_val_t = min(val, key=val.get)
    best_train_t = min(train, key=train.get)
    print(f"\nA val loss minimuma T = {best_val_t:g}-nél, a train lossé T = {best_train_t:g}-nél van.\n")
    return {"temps": temps, "val": val, "train": train}


# ---------------------------------------------------------------------------
# 2. Bemagolás
# ---------------------------------------------------------------------------
def match_lengths(text: str, corpus: str) -> list[int]:
    """Minden i pozícióra: a text[i:]-ből induló leghosszabb darab hossza, amely szó szerint megvan a korpuszban.

    Két mutatóval O(n) keresés elég: ha text[i:j] megvan a korpuszban, akkor text[i+1:j] is.
    """
    lengths, j = [], 0
    for i in range(len(text)):
        j = max(j, i)
        while j < len(text) and text[i : j + 1] in corpus:
            j += 1
        lengths.append(j - i)
    return lengths


def copy_stats(text: str, corpus: str, long_run: int = 50) -> dict:
    lengths = match_lengths(text, corpus)
    covered = [False] * len(text)
    for i, n in enumerate(lengths):
        if n >= long_run:
            covered[i : i + n] = [True] * n
    return {
        "longest": max(lengths),
        "mean": sum(lengths) / len(lengths),
        "covered": sum(covered) / len(covered),
    }


def mean_stats(stats: list[dict]) -> dict:
    return {
        "longest": max(s["longest"] for s in stats),
        "mean": sum(s["mean"] for s in stats) / len(stats),
        "covered": sum(s["covered"] for s in stats) / len(stats),
    }


def generate_samples(model, tok, device, prompt: str, temperature: float, n: int, length: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.tensor([tok.encode(prompt)] * n, device=device)
    out = model.generate(idx, length, temperature=temperature, generator=gen)
    return [tok.decode(row[len(prompt) :].tolist()) for row in out]


def verse_starts(text: str, min_len: int) -> list[int]:
    """Azok a pozíciók, ahol egy legalább min_len hosszú versszöveg kezdődik (a versszám után)."""
    starts, pos = [], 0
    for line in text.split("\n"):
        m = VERSE_RE.match(line)
        if m and len(line) - m.end() >= min_len:
            starts.append(pos + m.end())
        pos += len(line) + 1
    return starts


@torch.no_grad()
def verse_continuation(model, tok, device, text: str, n: int, seed: int, given=20, context=220):
    """Egy vers első `given` karakterét (és az előtte lévő szöveget) megadva mohón folytatja a verset.

    Mohó dekódolás (T = 0): a modell legvalószínűbb folytatása, véletlen nélkül.
    """
    rng = random.Random(seed)
    starts = [s for s in verse_starts(text, min_len=given + 30) if s + given >= context]
    picks = rng.sample(starts, n)
    prompts = [text[s + given - context : s + given] for s in picks]
    targets = [text[s + given : text.index("\n", s)] for s in picks]
    idx = torch.tensor([tok.encode(p) for p in prompts], device=device)
    out = model.generate(idx, max(map(len, targets)) + 1, temperature=0)
    results = []
    for p, t, row in zip(prompts, targets, out):
        g = tok.decode(row[context:].tolist()).split("\n")[0]
        prefix = next((i for i, (a, b) in enumerate(zip(g, t)) if a != b), min(len(g), len(t)))
        results.append({"prompt": p, "target": t, "generated": g, "prefix": prefix, "exact": g == t})
    return results


def part_memorization(model, tok, device, seed):
    train_text = (PREPARED_DIR / "train.txt").read_text(encoding="utf-8")
    val_text = (PREPARED_DIR / "val.txt").read_text(encoding="utf-8")
    n_samples, length = 4, 1500
    print("2a. BEMAGOLÁS – mennyi a szó szerinti egyezés a tanítószöveggel?\n")
    print("leghosszabb: a leghosszabb egyező darab (karakter);  átlag: az egy pozícióból induló egyezés átlaga;")
    print("≥50: a legalább 50 karakteres egyező darabokba eső karakterek aránya\n")
    rows = []
    # Viszonyítási alap: valódi bibliai szöveg, amelyet a modell nem látott. A Biblia sokat ismétli
    # önmagát („És szóla az Úr Mózesnek, mondván:”), ezért hosszú egyezés természetes módon is van.
    rng = random.Random(seed)
    chunks = [val_text[s : s + length] for s in rng.sample(range(len(val_text) - length), n_samples)]
    rows.append(("validációs szöveg (alap)", mean_stats([copy_stats(c, train_text) for c in chunks])))
    for t in (0.5, 0.8, 1.0, 1.2):
        samples = generate_samples(model, tok, device, "\n", t, n_samples, length, seed)
        rows.append((f"generált, T={t:g}", mean_stats([copy_stats(s, train_text) for s in samples])))
    print(f"{'szöveg':<26} {'leghosszabb':>11} {'átlag':>7} {'≥50':>7}")
    for label, s in rows:
        print(f"{label:<26} {s['longest']:>11} {s['mean']:>7.1f} {s['covered']:>7.1%}")

    print("\n2b. VERSFOLYTATÁS – a vers első 20 karaktere (és az előtte lévő szöveg) után, mohó dekódolással\n")
    verse = {}
    for label, text in (("tanító fejezetek", train_text), ("validációs fejezetek", val_text)):
        res = verse_continuation(model, tok, device, text, n=40, seed=seed)
        verse[label] = res
        exact = sum(r["exact"] for r in res) / len(res)
        prefix = sum(r["prefix"] for r in res) / len(res)
        avg_len = sum(len(r["target"]) for r in res) / len(res)
        print(f"{label:<22} szó szerint teljes vers: {exact:5.0%}   egyező előtag átlagosan: "
              f"{prefix:5.1f} / {avg_len:.0f} karakter")
    for label, res in verse.items():
        r = res[0]
        print(f"\nPélda ({label}):\n  …{r['prompt'][-60:]!r}\n  eredeti: {r['target']!r}\n  modell:  {r['generated']!r}")
    print()
    return {"copy": dict(rows), "verse": {k: [{kk: r[kk] for kk in ("prefix", "exact")} for r in v]
                                          for k, v in verse.items()}}


# ---------------------------------------------------------------------------
# 3. Szerkezet
# ---------------------------------------------------------------------------
def known_chapters() -> dict[str, int]:
    """Könyvnév → legnagyobb fejezetszám, a tanító- és a validációs szöveg fejezetcímeiből."""
    books: dict[str, int] = {}
    for split in ("train", "val"):
        for line in (PREPARED_DIR / f"{split}.txt").read_text(encoding="utf-8").split("\n"):
            m = HEADER_RE.match(line)
            if m:
                books[m[1]] = max(books.get(m[1], 0), int(m[2]))
    return books


def verse_order(text: str) -> tuple[int, int]:
    """(helyes, összes) szomszédos sorpár: vers után a következő szám, fejezetcím után az 1-es vers."""
    ok = total = 0
    lines = text.split("\n")
    for a, b in zip(lines, lines[1:]):
        mb = VERSE_RE.match(b)
        if not mb:
            continue
        ma = VERSE_RE.match(a)
        if ma:
            total += 1
            ok += int(mb[1]) == int(ma[1]) + 1
        elif HEADER_RE.match(a):
            total += 1
            ok += mb[1] == "1"
    return ok, total


def part_structure(model, tok, device, seed):
    books = known_chapters()
    print("3. SZERKEZET\n")
    print("a) Versszámok sorrendje szabadon generált szövegben (4 × 1500 karakter)")
    result = {"verse_order": {}}
    for t in (0.5, 0.8, 1.0, 1.2):
        samples = generate_samples(model, tok, device, "\n", t, 4, 1500, seed)
        ok, total = map(sum, zip(*(verse_order(s) for s in samples)))
        result["verse_order"][t] = ok / total
        print(f"   T={t:<4g} {ok:>3} / {total:<3} helyes ({ok / total:.0%})")

    n = 50
    print(f"\nb) Fejezetcímek: üres sor után ({n} minta, T=0.8)")
    samples = generate_samples(model, tok, device, "\n\n", 0.8, n, 90, seed)
    fmt = real_book = valid_chapter = first_verse = 0
    examples = []
    for s in samples:
        lines = s.split("\n")
        m = HEADER_RE.match(lines[0])
        if not m:
            continue
        fmt += 1
        real_book += m[1] in books
        valid_chapter += m[1] in books and 1 <= int(m[2]) <= books[m[1]]
        first_verse += len(lines) > 1 and lines[1].startswith("1 ")
        examples.append(lines[0])
    print(f"   „<könyv> <n>. rész” formájú: {fmt}/{n},  létező könyvnév: {real_book}/{n},  "
          f"létező fejezet: {valid_chapter}/{n},  utána 1-es vers: {first_verse}/{n}")
    invented = sorted({e for e in examples if HEADER_RE.match(e)[1] not in books})
    print("   Példák: " + " | ".join(examples[:4]))
    if invented:
        print("   Kitalált könyvnevek: " + " | ".join(invented[:4]))
    print()
    result["headers"] = {"n": n, "format": fmt, "real_book": real_book,
                         "valid_chapter": valid_chapter, "first_verse": first_verse}
    return result


# ---------------------------------------------------------------------------
# 4. Sebesség
# ---------------------------------------------------------------------------
def part_speed(name, seed):
    print("4. SEBESSÉG – generálás teljes (256 karakteres) kontextussal, KV-cache nélkül\n")
    val = load_tokens("val")
    result = {}
    devices = ["cpu"] + [d for d in ("mps", "cuda") if pick_device("auto") == d]
    print(f"{'eszköz':<6} {'sorozat':>7} {'ms/lépés':>9} {'karakter/s':>11}")
    for device in devices:
        model, _, _ = load_model(name, device)
        for batch in (1, 32):
            idx = val[: model.cfg.block_size].repeat(batch, 1).to(device)
            gen = torch.Generator().manual_seed(seed)
            model.generate(idx, 10, generator=gen)  # bemelegítés
            steps = 100
            t0 = time.perf_counter()
            model.generate(idx, steps, generator=gen)
            dt = (time.perf_counter() - t0) / steps
            result[f"{device}_b{batch}"] = batch / dt
            print(f"{device:<6} {batch:>7} {dt * 1000:>9.1f} {batch / dt:>11.0f}")
    print()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="gpt10m")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--parts", default="calib,memo,struct,speed")
    parser.add_argument("--seed", type=int, default=1908)
    args = parser.parse_args()
    parts = args.parts.split(",")

    device = pick_device(args.device)
    model, tok, meta = load_model(args.name, device)
    print(f"Modell: {args.name}, val loss {meta['val_loss']:.4f}, eszköz: {device}\n")
    results = {}
    t0 = time.perf_counter()
    if "calib" in parts:
        results["calibration"] = part_calibration(model, device)
    if "memo" in parts:
        results["memorization"] = part_memorization(model, tok, device, args.seed)
    if "struct" in parts:
        results["structure"] = part_structure(model, tok, device, args.seed)
    if "speed" in parts:
        results["speed"] = part_speed(args.name, args.seed)

    out = ROOT / "outputs" / f"sampling_{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"Eredmények: {out.relative_to(ROOT)}   ({(time.perf_counter() - t0) / 60:.1f} perc)")


if __name__ == "__main__":
    main()
