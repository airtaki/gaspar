"""1. fázis / a) A Károli-Biblia (1908) CSV letöltése.

Mit csinál?
  1. Letölti a CSV-t a data/raw/ mappába (csak a standard könyvtárral, külön csomag nélkül).
  2. Kiszámolja és kiírja a fájl SHA-256 lenyomatát.
  3. Ha a lenyomat eltér az ismerttől (EXPECTED_SHA256), figyelmeztet.

Miért kell a lenyomat?
  A link a repó aktuális állapotára mutat (HEAD), így a tartalma idővel változhat.
  A lenyomatból kiderül, hogy pontosan ugyanazon az adaton tanítunk-e, mint korábban.
  Ha a forrás megváltozik, a figyelmeztetés után eldönthetjük, elfogadjuk-e az új változatot.

Futtatás:
  uv run scripts/01_download.py          # csak akkor tölt le, ha még nincs meg a fájl
  uv run scripts/01_download.py --force  # mindenképp újra letölti
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/scrollmapper/bible_databases/HEAD/formats/csv/HunKar.csv"

# Az első letöltéskor (2026-12-12) mért lenyomat.
EXPECTED_SHA256 = "17b4e49def69eac3eef456299394fd35c98c24af9592af433056ba1bfe6c1549"

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TARGET = RAW_DIR / "HunKar.csv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="akkor is letölti, ha már megvan")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if TARGET.exists() and not args.force:
        print(f"Már megvan: {TARGET.relative_to(ROOT)}")
    else:
        print(f"Letöltés: {URL}")
        # Előbb ideiglenes fájlba töltünk, és csak a sikeres letöltés után nevezzük át,
        # így egy megszakadt letöltés nem hagy maga után félkész fájlt.
        tmp = TARGET.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(TARGET)

    size = TARGET.stat().st_size
    digest = sha256_of(TARGET)
    print(f"Méret:   {size:,} bájt")
    print(f"SHA-256: {digest}")

    if digest == EXPECTED_SHA256:
        print("Rendben: a lenyomat egyezik az ismerttel.")
    else:
        print("FIGYELEM: a lenyomat eltér az ismerttől – a forrás megváltozhatott.")
        print(f"         várt: {EXPECTED_SHA256}")


if __name__ == "__main__":
    main()
