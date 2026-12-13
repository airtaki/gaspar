"""8a. fázis: tokenizálók építése és összevetése (tanítás nélkül).

Mit csinál?
  1. A B formájú tanítószövegből (data/prepared/train.txt) felépíti az új tokenizálókat:
       alpha    – a magyar ábécé betűi (kettős betűk egy tokenként)
       syl1024  – szótagok, 1024-es szótár (a ritka szótagok betűkre bomlanak)
       syl2048  – ugyanez 2048-as szótárral
       bpe512 / bpe1024 / bpe2048 – saját BPE, karakterekből indulva
  2. Mindegyikkel kódolja a tanító- és a validációs szöveget, és ellenőrzi, hogy a dekódolás betűre
     pontosan visszaadja-e az eredetit.
  3. Kiírja a tokeneket a data/tok_<név>/ mappába (vocab.json, train.bin, val.bin, meta.json) –
     ezekből tanítunk a 8b-ben.
  4. Statisztikák: tömörítés (karakter/token), ritka tokenek, a BPE első összevonásai, a kettős betűk
     és a toldalékok helye a BPE-ben, példamondatok bontása minden tokenizálóval.

Futtatás:
  uv run scripts/14_tokenizers.py | tee outputs/tokenizers.log
"""

import json
from collections import Counter

import numpy as np

from gaspar.data import data_dir
from gaspar.tokenizer import (
    DIGRAPHS,
    AlphabetTokenizer,
    BPETokenizer,
    CharTokenizer,
    SyllableTokenizer,
    show_token,
)

TOKEN_DTYPE = np.uint16  # 65 536-nál kisebb szótárhoz elég
CHARS_PER_STEP = 64 * 256  # a karakterszintű alapmodell egy lépése: 64 sorozat × 256 karakter
BLOCK_SIZE = 256

EXAMPLES = [
    "3 És monda Isten: Legyen világosság: és lőn világosság.",
    "16 Mert úgy szerette Isten e világot, hogy az ő egyszülött Fiát adta,",
]
WORDS = ["asszonyoknak", "igazságot", "megértették", "királylyal", "gonoszszal", "házaitokban",
         "evangyéliom", "cselekedeteitekért", "Jeruzsálembe", "szentségtelenség"]
SUFFIXES = ["nak", "nek", "ban", "ben", "ból", "ből", "ba", "be", "hoz", "hez", "höz", "val", "vel",
            "tól", "től", "ról", "ről", "nál", "nél", "ért", "ság", "ség", "tok", "tek", "ünk", "unk",
            "ott", "ett", "ják", "nék", "ának", "ének", "aik", "eik", "hatok", "hetek"]


def build_all(train_text: str) -> dict:
    alpha = AlphabetTokenizer.build(train_text)
    tokenizers = {"char": CharTokenizer.build(train_text), "alpha": alpha}
    for size in (1024, 2048):
        tokenizers[f"syl{size}"] = SyllableTokenizer.build(train_text, size)
    bpe = BPETokenizer.train(train_text, 2048)  # a kisebb BPE-k ennek az elejét használják
    for size in (512, 1024, 2048):
        tokenizers[f"bpe{size}"] = BPETokenizer(bpe.base, bpe.merges[: size - len(bpe.base)])
    return tokenizers


def write_dataset(name: str, tok, ids: dict, texts: dict) -> None:
    directory = data_dir(f"data/tok_{name}")
    directory.mkdir(parents=True, exist_ok=True)
    tok.save(directory / "vocab.json")
    meta = {"tokenizer": name, "type": tok.type, "vocab_size": tok.vocab_size, "source": "data/prepared",
            "token_dtype": np.dtype(TOKEN_DTYPE).name}
    for split in ("train", "val"):
        np.array(ids[split], dtype=TOKEN_DTYPE).tofile(directory / f"{split}.bin")
        meta[f"{split}_tokens"] = len(ids[split])
        meta[f"{split}_chars"] = len(texts[split])
    (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main() -> None:
    source = data_dir("data/prepared")
    texts = {split: (source / f"{split}.txt").read_text(encoding="utf-8") for split in ("train", "val")}
    tokenizers = build_all(texts["train"])

    # 1–3. Kódolás, oda-vissza ellenőrzés, mentés, tömörítés
    print("Tömörítés és szótár (a karakter/token a validáción; a batch a 8b-hez: lépésenként 16 384 karakter)\n")
    print(f"{'név':<8} {'szótár':>6} {'train token':>12} {'val token':>10} {'kar./token':>10} "
          f"{'1 kar. tokenek':>14} {'ritka (<10×)':>12} {'nem látott':>10} {'batch':>6}")
    encoded = {}
    for name, tok in tokenizers.items():
        ids = {split: tok.encode(texts[split]) for split in texts}
        for split in texts:
            assert tok.decode(ids[split]) == texts[split], f"{name}/{split}: a dekódolás nem az eredeti!"
        encoded[name] = ids
        if name != "char":
            write_dataset(name, tok, ids, texts)
        counts = Counter(ids["train"])
        cpt = len(texts["val"]) / len(ids["val"])
        single = sum(1 for i in ids["val"] if len(tok.decode([i])) == 1) / len(ids["val"])
        rare = sum(1 for i in range(tok.vocab_size) if counts[i] < 10)
        unseen = sum(1 for i in range(tok.vocab_size) if counts[i] == 0)
        batch = round(CHARS_PER_STEP / cpt / BLOCK_SIZE)
        print(f"{name:<8} {tok.vocab_size:>6} {len(ids['train']):>12,} {len(ids['val']):>10,} {cpt:>10.2f} "
              f"{single:>14.1%} {rare:>12} {unseen:>10} {batch:>6}")
    print("\n(Oda-vissza ellenőrzés a teljes tanító- és validációs szövegen: mind rendben.)")
    print("(1 kar. tokenek: a validációs tokenek hány százaléka egyetlen karakter – szóköz, írásjel, vagy ritka")
    print(" egység, amely betűkre esett szét. Ritka: a tanítószövegben 10-nél kevesebbszer előforduló token.)")

    # Szótagok: hány féle van, és mennyit fed le a szótár?
    alpha = tokenizers["alpha"]
    units_train = Counter(SyllableTokenizer.units(texts["train"], alpha.split_letters))
    units_val = Counter(SyllableTokenizer.units(texts["val"], alpha.split_letters))
    multi = {u: c for u, c in units_train.items() if len(u) > 1}
    print(f"\nSzótagok: a tanítószövegben {len(multi):,} féle többkarakteres egység (szótag vagy szám).")
    for size in (1024, 2048):
        vocab = set(tokenizers[f"syl{size}"].tokens)
        covered = sum(c for u, c in units_val.items() if u in vocab) / sum(units_val.values())
        print(f"  syl{size}: a validáció szótag-előfordulásainak {covered:.1%}-a van a szótárban, a többi betűkre bomlik")

    # 4. A BPE belülről
    bpe = tokenizers["bpe2048"]
    base = len(bpe.base)
    print("\nA BPE első 40 összevonása (sorrendben; ␣ = szóköz):")
    first = [show_token(bpe.tokens[base + r]) for r in range(40)]
    for row in range(0, 40, 10):
        print("  " + "  ".join(f"{base + row + i:>4}:{t:<6}" for i, t in enumerate(first[row : row + 10])))

    def rank_of(token: str) -> str:
        ids = [i for i, t in enumerate(bpe.tokens) if t == token]
        return f"{ids[0] - base + 1}." if ids and ids[0] >= base else "–"

    print("\nA kettős betűk helye a BPE összevonásai között (hányadik összevonás hozta létre):")
    print("  " + "  ".join(f"{d}: {rank_of(d)}" for d in DIGRAPHS))
    print("\nToldalékok önálló tokenként a bpe2048-ban (hányadik összevonás; – = nincs ilyen token):")
    seen = [f"{s}: {rank_of(s)}" for s in SUFFIXES]
    for row in range(0, len(seen), 9):
        print("  " + "  ".join(seen[row : row + 9]))
    longest = sorted(set(bpe.tokens[base:]), key=lambda t: (-len(t), t))[:20]
    print("\nA bpe2048 leghosszabb tokenjei: " + ", ".join(show_token(t) for t in longest))
    whole = [t for t in bpe.tokens[base:] if t.startswith(" ") and t[1:].isalpha()]
    print(f"Szókezdő (szóközzel kezdődő) tokenek a bpe2048-ban: {len(whole)} – a leghosszabbak közül: "
          + ", ".join(show_token(t) for t in sorted(whole, key=len, reverse=True)[20:35]))

    # Példák
    names = ["char", "alpha", "syl1024", "syl2048", "bpe512", "bpe1024", "bpe2048"]
    for text in EXAMPLES:
        print(f"\n{text!r}")
        for name in names:
            pieces = [show_token(tokenizers[name].decode([i])) for i in tokenizers[name].encode(text)]
            print(f"  {name:<8} {len(pieces):>3} token: {'|'.join(pieces)}")
    print("\nSzavak (szóközzel az elején, ahogy a szövegben állnak):")
    for word in WORDS:
        row = []
        for name in ["alpha", "syl2048", "bpe512", "bpe1024", "bpe2048"]:
            tok = tokenizers[name]
            pieces = [show_token(tok.decode([i])) for i in tok.encode(" " + word)]
            row.append(f"{name}: {'|'.join(pieces)}")
        print(f"  {word}\n    " + "\n    ".join(row))


if __name__ == "__main__":
    main()
