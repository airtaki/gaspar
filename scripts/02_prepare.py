"""1. fázis / b) A tanítószöveg előállítása és felosztása tanító- és validációs halmazra.

Mit csinál?
  1. Beolvassa a letöltött CSV-t (data/raw/HunKar.csv).
  2. Tisztít: a ` jelet aposztrófra cseréli, az üres verseket kihagyja.
  3. Fejezetekbe csoportosítja a verseket, és a választott formára alakítja őket.
  4. A fejezetek véletlenszerű 10%-át a validációs halmazba teszi (rögzített seed).
  5. Kiírja: data/prepared/train.txt, val.txt, info.json, és statisztikát a képernyőre.
     A val_verse_mask.bin karakterenként 1 bájt: 1, ha a karakter a versek szövegéhez tartozik, 0, ha
     szerkezeti jel (fejezetcím, versszám, elválasztó szóköz vagy sortörés). Ezzel a három forma
     ugyanazokon a karaktereken mérhető (7. fázis, 8. csoport).
     (--out-dir esetén máshová; --train-fraction esetén a tanítófejezeteknek csak egy véletlen része
     kerül be, a validációs halmaz változatlan – ez a 7. fázis adatmennyiség-kísérletéhez kell.)

A három forma (--format):
  A  csak a versek, soronként egy:
       Kezdetben teremté Isten az eget és a földet.
  B  fejezetcím + számozott versek (alapértelmezés):
       Mózes első könyve 1. rész
       1 Kezdetben teremté Isten az eget és a földet.
  C  folyó szöveg: egy fejezet egy bekezdés, versszámok nélkül.

  Mindhárom formában üres sor választja el a fejezeteket.

Miért fejezetenként osztunk, és nem versenként?
  A szomszédos versek nagyon hasonlók (ismétlődő szerkezetek, ugyanaz a történet).
  Ha versenként kevernénk, minden validációs vers mellett ott lenne a szomszédja
  a tanítóhalmazban, és a validációs loss túl optimista lenne (adatszivárgás).

Futtatás:
  uv run scripts/02_prepare.py                 # B forma, 10% validáció, seed 1908
  uv run scripts/02_prepare.py --format A
  uv run scripts/02_prepare.py --train-fraction 0.3 --out-dir data/frac30
"""

import argparse
import collections
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "HunKar.csv"
DEFAULT_OUT = "data/prepared"

# A CSV angol könyvnevei → a Károli-hagyomány magyar nevei.
# Az írásmód a szövegben előforduló alakokat követi (pl. Ésaiás, Timótheus, thessalonikabeliek),
# hogy a címek ne vigyenek be a korpuszétól eltérő helyesírást.
BOOK_NAMES = {
    "Genesis": "Mózes első könyve",
    "Exodus": "Mózes második könyve",
    "Leviticus": "Mózes harmadik könyve",
    "Numbers": "Mózes negyedik könyve",
    "Deuteronomy": "Mózes ötödik könyve",
    "Joshua": "Józsué könyve",
    "Judges": "A bírák könyve",
    "Ruth": "Ruth könyve",
    "I Samuel": "Sámuel első könyve",
    "II Samuel": "Sámuel második könyve",
    "I Kings": "A királyok első könyve",
    "II Kings": "A királyok második könyve",
    "I Chronicles": "A krónika első könyve",
    "II Chronicles": "A krónika második könyve",
    "Ezra": "Ezsdrás könyve",
    "Nehemiah": "Nehémiás könyve",
    "Esther": "Eszter könyve",
    "Job": "Jób könyve",
    "Psalms": "A zsoltárok könyve",
    "Proverbs": "A példabeszédek könyve",
    "Ecclesiastes": "A prédikátor könyve",
    "Song of Solomon": "Énekek éneke",
    "Isaiah": "Ésaiás próféta könyve",
    "Jeremiah": "Jeremiás próféta könyve",
    "Lamentations": "Jeremiás siralmai",
    "Ezekiel": "Ezékiel próféta könyve",
    "Daniel": "Dániel próféta könyve",
    "Hosea": "Hóseás próféta könyve",
    "Joel": "Jóel próféta könyve",
    "Amos": "Ámós próféta könyve",
    "Obadiah": "Abdiás próféta könyve",
    "Jonah": "Jónás próféta könyve",
    "Micah": "Mikeás próféta könyve",
    "Nahum": "Náhum próféta könyve",
    "Habakkuk": "Habakuk próféta könyve",
    "Zephaniah": "Sofóniás próféta könyve",
    "Haggai": "Aggeus próféta könyve",
    "Zechariah": "Zakariás próféta könyve",
    "Malachi": "Malakiás próféta könyve",
    "Matthew": "Máté írása szerint való szent evangyéliom",
    "Mark": "Márk írása szerint való szent evangyéliom",
    "Luke": "Lukács írása szerint való szent evangyéliom",
    "John": "János írása szerint való szent evangyéliom",
    "Acts": "Az apostolok cselekedetei",
    "Romans": "Pál apostol levele a rómabeliekhez",
    "I Corinthians": "Pál apostol első levele a korinthusbeliekhez",
    "II Corinthians": "Pál apostol második levele a korinthusbeliekhez",
    "Galatians": "Pál apostol levele a galatákhoz",
    "Ephesians": "Pál apostol levele az efézusbeliekhez",
    "Philippians": "Pál apostol levele a filippibeliekhez",
    "Colossians": "Pál apostol levele a kolossébeliekhez",
    "I Thessalonians": "Pál apostol első levele a thessalonikabeliekhez",
    "II Thessalonians": "Pál apostol második levele a thessalonikabeliekhez",
    "I Timothy": "Pál apostol első levele Timótheushoz",
    "II Timothy": "Pál apostol második levele Timótheushoz",
    "Titus": "Pál apostol levele Titushoz",
    "Philemon": "Pál apostol levele Filemonhoz",
    "Hebrews": "A zsidókhoz írt levél",
    "James": "Jakab apostol levele",
    "I Peter": "Péter apostol első levele",
    "II Peter": "Péter apostol második levele",
    "I John": "János apostol első levele",
    "II John": "János apostol második levele",
    "III John": "János apostol harmadik levele",
    "Jude": "Júdás apostol levele",
    "Revelation of John": "János apostol mennyei jelenésekről való könyve",
}


def clean(text: str) -> str:
    """Csak a nyilvánvaló hibák javítása.

    A ` (backtick) az Ésaiás 28:23 és 32:9 versben hangkiesést jelöl (szavam` = szavamat),
    vagyis valójában aposztróf.
    """
    return text.replace("`", "'").strip()


def load_chapters() -> list[dict]:
    """A versek fejezetekbe csoportosítva, a kanonikus sorrendben.

    Üres versek: az adatbázis egységes (angol) versszámozást használ, ezért ahol a magyar
    szöveg máshogy tagolódik, ott üres sorok maradnak. Három vers ténylegesen hiányzik
    (Jn 21:1, ApCsel 12:6, 15:18). Mindegyiket kihagyjuk.
    """
    chapters: list[dict] = []
    skipped = 0
    with RAW_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            text = clean(row["Text"])
            if not text:
                skipped += 1
                continue
            key = (row["Book"], int(row["Chapter"]))
            if not chapters or chapters[-1]["key"] != key:
                chapters.append({"key": key, "verses": []})
            chapters[-1]["verses"].append((int(row["Verse"]), text))
    print(f"Kihagyott üres versek: {skipped}")
    return chapters


def render_parts(chapter: dict, fmt: str) -> list[tuple[str, bool]]:
    """Egy fejezet darabjai a választott formában: (szöveg, versszöveg-e) párok, a végén sortöréssel."""
    book, num = chapter["key"]
    verses = chapter["verses"]
    parts: list[tuple[str, bool]] = []
    if fmt == "A":
        for _, text in verses:
            parts += [(text, True), ("\n", False)]
    elif fmt == "B":
        parts.append((f"{BOOK_NAMES[book]} {num}. rész\n", False))
        for v, text in verses:
            parts += [(f"{v} ", False), (text, True), ("\n", False)]
    elif fmt == "C":
        for k, (_, text) in enumerate(verses):
            parts += [(" " if k else "", False), (text, True)]
        parts.append(("\n", False))
    else:
        raise ValueError(f"ismeretlen forma: {fmt}")
    return parts


def render(chapter: dict, fmt: str) -> tuple[str, list[int]]:
    """Egy fejezet szövege és karakterenkénti versszöveg-maszkja (1 = a vers szövegéhez tartozik)."""
    parts = render_parts(chapter, fmt)
    return "".join(t for t, _ in parts), [int(v) for t, v in parts for _ in t]


def join_chapters(rendered: list[tuple[str, list[int]]]) -> tuple[str, list[int]]:
    """A fejezeteket üres sor választja el egymástól (a közbeszúrt sortörés nem versszöveg)."""
    text = "\n".join(t for t, _ in rendered)
    mask: list[int] = []
    for k, (_, m) in enumerate(rendered):
        mask += ([0] if k else []) + m
    assert len(mask) == len(text)
    return text, mask


def describe(name: str, text: str) -> collections.Counter:
    counts = collections.Counter(text)
    print(f"  {name:5}  {len(text):>10,} karakter   {len(counts):>3} különböző karakter")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=["A", "B", "C"], default="B", help="a tanítószöveg formája")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="a validációs fejezetek aránya")
    parser.add_argument("--seed", type=int, default=1908, help="a véletlen felosztás magja")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="a tanítófejezetek ekkora véletlen része kerül be (a validáció nem változik)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT, help="kimeneti mappa (a projekt gyökeréhez képest)")
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    if not 0 < args.train_fraction <= 1:
        raise SystemExit("A --train-fraction 0 és 1 közötti szám legyen.")

    if not RAW_CSV.exists():
        raise SystemExit("Hiányzik a CSV – előbb futtasd: uv run scripts/01_download.py")

    chapters = load_chapters()
    missing = {book for book, _ in (c["key"] for c in chapters)} - BOOK_NAMES.keys()
    if missing:
        raise SystemExit(f"Nincs magyar név ezekhez a könyvekhez: {missing}")
    print(f"Fejezetek: {len(chapters)}, versek: {sum(len(c['verses']) for c in chapters):,}")

    # Véletlen fejezetek a validációhoz. A rögzített seed miatt minden futás ugyanazt adja.
    # A kiválasztás után mindkét halmaz megtartja a kanonikus sorrendet.
    rng = random.Random(args.seed)
    n_val = round(len(chapters) * args.val_fraction)
    val_idx = set(rng.sample(range(len(chapters)), n_val))

    # Adatmennyiség-kísérlet: a tanítófejezeteknek csak egy véletlen része. Külön véletlenszám-generátor,
    # így a validációs halmaz pontosan ugyanaz marad, mint a teljes adatnál.
    train_idx = [i for i in range(len(chapters)) if i not in val_idx]
    if args.train_fraction < 1:
        n_keep = round(len(train_idx) * args.train_fraction)
        train_idx = random.Random(args.seed + 1).sample(train_idx, n_keep)
    train_keep = set(train_idx)

    train_parts, val_parts = [], []
    for i, ch in enumerate(chapters):
        if i in val_idx:
            val_parts.append(render(ch, args.format))
        elif i in train_keep:
            train_parts.append(render(ch, args.format))
    train_text, _ = join_chapters(train_parts)
    val_text, val_mask = join_chapters(val_parts)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (out_dir / "val.txt").write_text(val_text, encoding="utf-8")
    (out_dir / "val_verse_mask.bin").write_bytes(bytes(val_mask))

    val_chapters = [f"{chapters[i]['key'][0]} {chapters[i]['key'][1]}" for i in sorted(val_idx)]
    info = {
        "format": args.format,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "train_fraction": args.train_fraction,
        "train_chapters": len(train_idx),
        "val_chapters": val_chapters,
    }
    (out_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nForma: {args.format}   seed: {args.seed}   validáció: {n_val} fejezet   "
          f"tanító: {len(train_idx)} fejezet ({args.train_fraction:.0%})   → {out_dir.relative_to(ROOT)}")
    train_counts = describe("train", train_text)
    val_counts = describe("val", val_text)
    print(f"  a validáció versszöveg-karakterei: {sum(val_mask):,} ({sum(val_mask) / len(val_text):.1%})")
    print(f"  arány: a validáció a teljes szöveg {len(val_text) / (len(train_text) + len(val_text)):.1%}-a")

    # Fontos ellenőrzés a karakterszintű tokenizáláshoz: ha a validációs halmazban olyan
    # karakter van, ami a tanítóban nincs, azt a modell nem ismeri, és el sem tudja kódolni.
    only_val = set(val_counts) - set(train_counts)
    print(f"  csak a validációban előforduló karakter: {sorted(only_val) or 'nincs'}")

    vocab = "".join(sorted(set(train_counts) | set(val_counts)))
    print(f"\nSzótár ({len(vocab)} karakter): {vocab!r}")
    rare = sorted((n, ch) for ch, n in (train_counts + val_counts).items() if n < 100)
    print("Ritka karakterek (<100):", ", ".join(f"{ch!r}×{n}" for n, ch in rare))

    print("\nA tanítószöveg eleje:\n" + "-" * 60)
    print(train_text[:600])
    print("-" * 60)


if __name__ == "__main__":
    main()
