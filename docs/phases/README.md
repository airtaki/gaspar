# Fázisok

Kis GPT-nyelvmodell a nulláról, Karpathy nanoGPT / „Let's build GPT” mintájára,
a revideált Károli-Biblia (1908) szövegén tanítva. Tanulóprojekt, nem termék.

Ez a projekt munkanaplója: fázisonként a döntések, a mérések, a várakozások és
az eredmények, abban a sorrendben, ahogy születtek. A történet és a tanulságok
röviden az [összefoglalóban](../summary.md) vannak, a futtatási parancsok a
[parancsok](../commands.md) között.

| # | Fázis | Miről szól |
|---|---|---|
| 0 | [Környezet](0-environment.md) | uv, PyTorch MPS, mappaszerkezet |
| 1 | [Adat](1-data.md) | letöltés, tisztítás, formázás, train/val felosztás |
| 2 | [Tokenizálás](2-tokenization.md) | karakterszintű kódoló/dekódoló |
| 3 | [Bigram alapmodell](3-bigram.md) | tanítási ciklus, loss |
| 4 | [Self-attention és transformer](4-attention.md) | self-attention lépésről lépésre → transformer blokk |
| 5 | [Tanítás élesben](5-training.md) | AdamW, kiértékelés, checkpoint, dropout |
| 6 | [Generálás](6-generation.md) | temperature, top-k, top-p, kezdőszöveg; mérések |
| 7 | [Kísérletek](7-experiments.md) | modellméret, kontextus, adatforma (A/B/C), hosszabb tanítás, GELU, súlymegosztás, bfloat16 |
| 8 | [Tokenizálók](8-tokenizers.md) | ábécé, szótag, saját BPE (512/1024/2048), összevetés bit/karakterben; BPE-dropout |
| 9 | [Böngészős változat](9-browser.md) | generálás TypeScriptben, böngészőben: saját forward, KV-cache, felület |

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
- Minden fázis egy-egy számozott, önállóan futtatható szkript a `scripts/` mappában.

## Loss-létra

| Modell | Val loss (nat/karakter) | bit/karakter | Paraméterek |
|---|---|---|---|
| Egyenletes | 4,500 | 6,49 | 0 |
| Unigram (számolt) | 3,309 | 4,77 | 90 |
| Bigram (számolt) | 2,532 | 3,65 | 8 100 |
| Bigram (tanított) | 2,542 | 3,67 | 8 100 |
| Tr. 0: beágyazás + pozíció, figyelem nélkül | 2,535 | 3,66 | 39 514 |
| Tr. 1: + egy figyelőfej | 2,363 | 3,41 | 88 666 |
| Tr. 2: + 4 fej | 2,126 | 3,07 | 88 666 |
| Tr. 3: + feed-forward | 1,960 | 2,83 | 220 378 |
| Tr. 4: + 4 blokk (maradék, norma nélkül) | 3,309 | 4,77 | 762 970 |
| Tr. 5: + reziduális kapcsolatok | 1,429 | 2,06 | 829 018 |
| Tr. 6: + LayerNorm (teljes GPT-blokk) | 1,286 | 1,86 | 831 322 |
| GPT 10M (5. fázis, dropout, lr-ütemezés; becslés) | 1,019 | 1,47 | 10 808 154 |
| GPT 10M, pontos kiértékelés (7a) | 1,021 | 1,47 | 10 808 154 |
| GPT 10M, 10 000 lépés (7. fázis, 2. csoport) | **0,999** | **1,44** | 10 808 154 |
| GPT 21M, 12 réteg (7. fázis, 4. csoport) | 1,001 | 1,44 | 21 448 026 |
| *Csúszóablakos mérce (≥ 224 kar. előzmény):* GPT 10M alapmodell | 0,972 | 1,40 | 10 808 154 |
| *Csúszóablakos:* GPT 10M, GELU (7. fázis, 7. csoport) | 0,966 | 1,39 | 10 808 154 |
| *Csúszóablakos:* GPT 10M, 10 000 lépés | **0,950** | **1,37** | 10 808 154 |
| *Csúszóablakos, nat/karakter:* BPE 512 (8. fázis) | 0,969 | 1,40 | 11 132 672 |
