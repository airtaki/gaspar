# Gaspar – terv

Kis GPT-nyelvmodell a nulláról, Karpathy nanoGPT / „Let's build GPT” mintájára,
a revideált Károli-Biblia (1908) szövegén tanítva. Tanulóprojekt, nem termék.

## Alapadatok

- **Forrás:** [scrollmapper/bible_databases – HunKar.csv](https://raw.githubusercontent.com/scrollmapper/bible_databases/HEAD/formats/csv/HunKar.csv)
- **Méret:** ~3,8 millió karakter, 80 különböző karakter, ~600 ezer szó, 31 170 vers, 66 könyv, 1189 fejezet
- **Tokenszám:** karakterszinten ~3,8 M; saját BPE-vel (2–4 ezres szótár) becslés szerint ~1–1,3 M
- **Várható modellméret:** 5–10 M paraméter, több epoch, dropouttal
- **Várható eredmény:** Károli-stílusú, nyelvtanilag hihető, de tartalmilag értelmetlen szöveg
- **Eszközök:** Python 3.14 + PyTorch (Apple GPU / MPS), `uv` csomagkezelő
- **Gép:** Apple M5 Max, 64 GB

## Munkamód

- Minden fázist előbb közösen megtervezünk, kód csak jóváhagyás után készül.
- Fájlnevek angolul, tartalom magyarul.
- Commit és push csak kézzel (nem Claude végzi).
- Minden fázis egy-egy számozott, önállóan futtatható szkript a `scripts/` mappában.

## Fázisok

| # | Fázis | Állapot |
|---|---|---|
| 0 | Környezet: uv, PyTorch MPS, mappaszerkezet | ✅ kész |
| 1 | Adat: letöltés, tisztítás, formázás, train/val felosztás | ✅ kész |
| 2 | Tokenizálás: karakterszintű kódoló/dekódoló | ⏳ |
| 3 | Bigram alapmodell, tanítási ciklus, loss | ⏳ |
| 4 | Self-attention lépésről lépésre → transformer blokk | ⏳ |
| 5 | Tanítás élesben: AdamW, kiértékelés, checkpoint, dropout | ⏳ |
| 6 | Generálás: temperature, top-k, kezdőszöveg | ⏳ |
| 7 | Kísérletek: modellméret, kontextus, adatforma (A/B/C) | ⏳ |
| 8 | *(opcionális)* Saját BPE-tokenizáló | ⏳ |
| 9 | *(opcionális)* Generálás TypeScriptben, böngészőben | ⏳ |

## Döntések

### 0. fázis
- `uv` + `pyproject.toml` + `uv.lock` → reprodukálható környezet.
- Python 3.14 (a PyTorch által támogatott; a gépen lévő 3.15-öt a PyTorch még nem feltétlenül támogatja).
- Függőség csak az, amire épp szükség van (most: `torch`, valamint a `numpy`, mert a PyTorch figyelmeztet, ha hiányzik).
- Számozott `.py` szkriptek notebook helyett: nincs rejtett állapot, git-ben jól követhető.
- Mérés (`00_check_env.py`): 4096×4096-os mátrixszorzás CPU-n ~1,7 TFLOP/s, MPS-en ~15 TFLOP/s (~8,6×).

### 1. fázis
- **CSV** forrás (lapos szerkezet, kisebb, mint a JSON).
- **Letöltéskor SHA-256 lenyomat** – a `HEAD` link tartalma idővel változhat.
- **Tisztítás:** csak a nyilvánvaló hibák javítása, a szöveget nem „szépítjük”.
- **Tanítószöveg-forma:** alapértelmezés a **B** (fejezetcím magyar könyvnévvel + számozott versek);
  az A (csak versek) és C (folyó szöveg) kapcsolóval előállítható, a 7. fázisban összevetjük.
- **Train/val felosztás:** a fejezetek véletlenszerű 10%-a a validációs halmazba (rögzített seed).
  Fejezetenként, nem versenként, mert a szomszédos versek hasonlósága adatszivárgást okozna.
  Ismert maradék szivárgás: párhuzamos helyek (Királyok–Krónikák, evangéliumok).
- **Ismert adathibák:**
  - A `` ` `` (4 db, Ésaiás 28:23 és 32:9) hangkiesést jelöl (*szavam'* = *szavamat*) → aposztrófra cseréljük.
  - 44 üres vers. A többségük abból adódik, hogy az adatbázis egységes (angol) versszámozást használ,
    és ahol a magyar szöveg máshogy tagolódik, ott üres helyek maradnak. Ténylegesen hiányzik:
    Jn 21:1, ApCsel 12:6, ApCsel 15:18. Mindegyiket kihagyjuk.
- **Eredmény (B forma, seed 1908):** train 3 523 191, val 407 215 karakter (10,4%), 119 validációs fejezet.
  Szótár: 90 karakter (az eredeti 80 + a versszámok 10 számjegye). A validációban nincs a tanítóból hiányzó karakter.

### Futtatás

```bash
uv run scripts/00_check_env.py
uv run scripts/01_download.py
uv run scripts/02_prepare.py          # --format A|B|C, --seed, --val-fraction
```
