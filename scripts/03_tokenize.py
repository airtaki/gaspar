"""2. fázis: karakterszintű tokenizálás.

Mit csinál?
  1. A tanítószövegből (train.txt) felépíti a szótárat, és elmenti: data/prepared/vocab.json.
  2. Ellenőrzi, hogy a validációs szöveg minden karaktere benne van-e a szótárban.
  3. Kódolja mindkét halmazt, és ellenőrzi, hogy a dekódolás visszaadja-e az eredeti szöveget.
  4. A tokeneket bináris fájlba menti (train.bin, val.bin), tokenenként egy bájton.

Miért csak a tanítószövegből épül a szótár?
  Mert a modell semmit nem „láthat” a validációs halmazból, a szótárat sem.
  Ha a validációban új karakter lenne, azt a modell nem tudná kezelni; ezt jobb itt kideríteni.

Futtatás:
  uv run scripts/03_tokenize.py
"""

import json

import numpy as np

from gaspar.data import PREPARED_DIR, TOKEN_DTYPE
from gaspar.tokenizer import CharTokenizer


def main() -> None:
    train_path, val_path = PREPARED_DIR / "train.txt", PREPARED_DIR / "val.txt"
    if not train_path.exists():
        raise SystemExit("Hiányzik a train.txt – előbb futtasd: uv run scripts/02_prepare.py")
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    fmt = json.loads((PREPARED_DIR / "info.json").read_text(encoding="utf-8"))["format"]
    print(f"Tanítószöveg-forma: {fmt}")

    # 1. Szótár a tanítószövegből
    tok = CharTokenizer.build(train_text)
    unknown = sorted(set(val_text) - set(tok.chars))
    if unknown:
        raise SystemExit(f"A validációban a szótárban nem szereplő karakter van: {unknown}")
    if tok.vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
        raise SystemExit(f"A szótár ({tok.vocab_size}) nem fér el {TOKEN_DTYPE.__name__} típusban")
    tok.save(PREPARED_DIR / "vocab.json")

    print(f"\nSzótár: {tok.vocab_size} token")
    for row_start in range(0, tok.vocab_size, 10):
        cells = [f"{i:>2}:{ch!r:<5}" for i, ch in enumerate(tok.chars[row_start : row_start + 10], row_start)]
        print("  " + " ".join(cells))

    # 2. Kódolás és oda-vissza ellenőrzés a teljes szövegen
    for name, text in [("train", train_text), ("val", val_text)]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text, f"{name}: a dekódolás nem adja vissza az eredeti szöveget!"
        arr = np.array(ids, dtype=TOKEN_DTYPE)
        out = PREPARED_DIR / f"{name}.bin"
        arr.tofile(out)
        print(f"\n{name}: {len(arr):,} token → {out.name} ({out.stat().st_size:,} bájt), oda-vissza: rendben")

    # 3. Szemléltetés
    sample = "És monda Isten: Legyen világosság"
    ids = tok.encode(sample)
    print(f"\nPélda:\n  {sample!r}\n  → {ids}\n  → {tok.decode(ids)!r}")


if __name__ == "__main__":
    main()
