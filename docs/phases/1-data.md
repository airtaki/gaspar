# 1. fázis – Adat

**Feladat:** letöltés, tisztítás, formázás, train/val felosztás. **Szkriptek:** `01_download.py`, `02_prepare.py`.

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

---

← [0. fázis – Környezet](0-environment.md) · [Fázisok](README.md) · [2. fázis – Tokenizálás](2-tokenization.md) →
