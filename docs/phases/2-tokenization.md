# 2. fázis – Tokenizálás

**Feladat:** karakterszintű kódoló/dekódoló. **Szkriptek:** `03_tokenize.py`.

- **Közös kód a `gaspar/` csomagban** (`tokenizer.py`, `data.py`), a `pyproject.toml`-ban telepíthető csomagként.
  A modell és a tanítási ciklus mindig a szkriptben marad, hogy egy fájlból látható legyen, mi történik.
- **A szótár csak a tanítószövegből épül**; a szkript ellenőrzi, hogy a validációban nincs ismeretlen karakter.
- **Rendezett karakterlista → determinisztikus ID-k** (`\n` = 0, szóköz = 1, …, a magyar ékezetesek a `z` után,
  mert a rendezés Unicode-kódpont szerinti). Mentve: `data/prepared/vocab.json`.
- **Tokenek binárisan, `uint8`-ként** (`train.bin`, `val.bin`), mert a szótár < 256. BPE-nél `uint16` kell majd.
- Oda-vissza ellenőrzés (`decode(encode(x)) == x`) a teljes szövegen: rendben.

---

← [1. fázis – Adat](1-data.md) · [Fázisok](README.md) · [3. fázis – Bigram alapmodell](3-bigram.md) →
