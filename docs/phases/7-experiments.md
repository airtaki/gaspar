# 7. fázis – Kísérletek

**Feladat:** modellméret, kontextus, adatforma (A/B/C), hosszabb tanítás, GELU, súlymegosztás, bfloat16. **Szkriptek:** `12_experiments.py`, `13_compare.py`.

## Módszer

Egyszerre egy változtatás a `gpt10m`-hez képest; előre leírt várakozás; zajszint mérése;
összehasonlítás a **teljes validációs szövegen**, egymást nem átfedő 256-os ablakokban (`gaspar/evaluate.py`),
nem a tanítás közbeni 100 véletlen adagos becslésen.

## Eszközök

`gaspar/experiments.py` (a kísérletek listája), `12_experiments.py` (futtató: átugorja a
kész futásokat, a megszakadtat folytatja, a végén törli a `last.pt`-t), `13_compare.py` (táblázat, zajszint,
pozíció szerinti loss ábrája). A `08_train.py` a tanítás végén `summary.json`-t ír.

## 7a – az alapmodell pontosan

Val **1,0210** (a becslés 1,0188 volt), train 0,8893, rés 0,132.

## 7a – loss a kontextuson belüli pozíció szerint

(`outputs/position_gpt10m.png`, val, sávátlagok):

| pozíció | 0 | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64–127 | 128–255 |
|---|---|---|---|---|---|---|---|---|---|
| val | 2,572 | 2,079 | 1,566 | 1,253 | 1,145 | 1,072 | 1,033 | 0,993 | 0,982 |

- A 0. pozíció (semmi előzmény) 2,57 ≈ a bigram 2,53-a; néhány karakter után jön a nagy javulás, 64 fölött
  már csak századok. → Az 512-es kontextustól kicsi nyereség várható.
- **A train–val rés a hosszú kontextusnál nyílik ki:** a 0. pozíción ~0, az előzmény hosszával fokozatosan
  nő, a 128–255. pozíción ~0,14.
  A túltanulás a hosszú távú mintázatok (részletek, fordulatok egyedi folytatásai) megtanulásában van.
- Csapda a 6. csoporthoz: más kontextushosszú modellek ablakonkénti átlaga nem összevethető (512-es ablakban
  több a hosszú előzményű pozíció) → ott minden karaktert azonos maximális előzménnyel kell mérni.

## 1–3. csoport

(`uv run scripts/13_compare.py --groups 0,1,2,3`, teljes val, legjobb checkpoint):

| futás | változás | leg. lépés | val | train | rés | Δ val |
|---|---|---|---|---|---|---|
| gpt10m | alapmodell (dropout 0,2, 5000 lépés) | 5000 | 1,0210 | 0,889 | 0,132 | |
| seed1 | seed 1 | 4750 | 1,0226 | 0,894 | 0,128 | +0,0016 |
| seed2 | seed 2 | 4750 | 1,0219 | 0,895 | 0,127 | +0,0009 |
| steps10k | 10 000 lépés | 8500 | **0,9992** | 0,773 | 0,226 | **−0,0218** |
| dropout0 | dropout 0 | **2250** | 1,0968 | 0,917 | 0,179 | +0,0758 |
| dropout01 | dropout 0,1 | 5000 | 1,0128 | 0,783 | 0,230 | −0,0082 |
| dropout03 | dropout 0,3 | 5000 | 1,0615 | 0,976 | 0,086 | +0,0405 |

- **Zajszint:** 3 seed szórása 0,0008, terjedelme 0,0016. Ennél kisebb eltérés nem jelent semmit; a fenti
  különbségek mind ennek sokszorosai.
- **Hosszabb tanítás (−0,022):** a val 7000 lépés után már alig mozdul (1,003 → 0,997), közben a rés 0,13-ról
  0,23-ra nő. Kétszeres számítás, ~2% nyereség; a további lépések szinte csak magolást hoznának.
  Érdekesség: 5000 lépésnél a 10k-s futás még *rosszabb* (1,030), mert ott a tanulási ráta még magas —
  a koszinuszos ütemezés végi lehűlés sokat ad.
- **Dropout 0 – tankönyvi túltanulás:** a val 2250 lépés körül a legjobb (pontosan mérve 1,097), utána emelkedik, az 5000.
  lépésnél 1,386, miközben a train 0,49-ig esik. A legjobb checkpoint mentése itt korai leállításként
  működött; nélküle 1,39 lenne az eredmény.
- **Dropout 0,1 jobb, mint 0,2 (−0,008, ~10× a zaj):** 5000 lépésnél a 0,2 még túl erős fék; a 0,1 a modellt
  jobban illeszti, és a val még nem fordult fel. Hosszabb tanításnál ez megfordulhat (a rés már most 0,23).
- **Dropout 0,3:** a legkisebb rés (0,086), de alultanul: a train is magas. A regularizálás ára a lassabb tanulás.
- **Hol a különbség? (val, Δ az alapmodellhez pozíciósávonként)**

  | futás | 0 | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64–127 | 128–255 |
  |---|---|---|---|---|---|---|---|---|---|
  | steps10k | +0,001 | −0,001 | −0,001 | −0,005 | −0,016 | −0,022 | −0,026 | −0,026 | −0,020 |
  | dropout01 | −0,003 | −0,002 | +0,006 | −0,006 | −0,012 | −0,007 | −0,010 | −0,010 | −0,007 |
  | dropout03 | +0,015 | +0,001 | +0,008 | +0,020 | +0,031 | +0,040 | +0,042 | +0,040 | +0,043 |
  | dropout0 | +0,037 | +0,045 | +0,096 | +0,069 | +0,078 | +0,069 | +0,069 | +0,072 | +0,081 |

  A rövid előzményű jóslás (0–7. pozíció, kb. „a következő betű a szón belül”) már az alapmodellben kész;
  a hosszabb tanítás és a gyengébb dropout csak a 8+ karakteres előzménynél nyer. Ugyanott nyílik ki a rés
  is: a hosszú kontextus egyszerre a tanulás és a túltanulás terepe.
- **Következtetés a további kísérletekhez:** az alapbeállítás (dropout 0,2, 5000 lépés) maradhat
  összehasonlítási alapnak; a „legjobb recept” jelölt: dropout 0,1 és 7–8000 lépés — ezt egy későbbi
  csoportban érdemes kipróbálni, külön, nem a többi változtatással együtt.

## A folytatás terve (két körben)

A várakozásokat a futások *előtt* írtuk le:

| Cs. | Kérdés | Futások | Várakozás |
|---|---|---|---|
| 4 | Modellméret | `small3m` 4×4×256, `deep21m` 12×6×384, `wide25m` 8×8×512 | A kicsi ~+0,08; a nagyok csak kicsit jobbak, korábbi legjobb lépéssel – az adat a szűk keresztmetszet |
| 5 | Adatmennyiség (a tanítófejezetek véletlen része, a val változatlan, közös szótár) | `frac10`, `frac30` (1,08 M karakter ≈ tiny Shakespeare), `frac60` | Korábbi túltanulás; `frac30` ~1,15–1,25 → szétválasztja az adat és a szöveg hatását |
| 6 | Kontextushossz (csúszóablakos kiértékeléssel) | 128, 512 | 128: +0,01–0,02; 512: legfeljebb −0,01 |
| 7 | GELU; súlymegosztás | 2 futás | GELU ±0,005; súlymegosztás ~0 (90 tokennél) |
| 8 | Adatforma A / C (csak a verszövegen mérve) | 2 futás | ±0,01; C talán hajszállal jobb. Ebből lesz a számok nélküli modell is |
| 9 | bfloat16 | 1 futás | MPS-en kicsi vagy semmi gyorsulás, loss ±0,005 |
| 10 | Legjobb recept (a nyertesek együtt) | 1–2 futás | Összeadódnak-e a hatások? |

1. kör: 4–5. csoport (`--data-dir`, `--train-fraction`, `--vocab-from`; a futtató az adatváltozatot magától
elkészíti). 2. kör: 6–10. csoport (csúszóablakos és maszkolt kiértékelés, `--activation`, `--tie-weights`,
`--dtype`, `10_generate.py --plain`).

## 4–5. csoport – 1. kör

(`uv run scripts/13_compare.py --groups 0,4,5`; ábrák: `outputs/position_groups045.png`,
`outputs/loss_gpt10m_small3m_deep21m_wide25m.png`, `outputs/loss_gpt10m_frac10_frac30_frac60.png`):

| futás | változás | param. | tanítókar. | leg. lépés | val | train | rés | Δ val | perc |
|---|---|---|---|---|---|---|---|---|---|
| gpt10m | alapmodell 6×6×384 | 10,8 M | 3,52 M | 5000 | 1,0210 | 0,889 | 0,132 | | 14,5 |
| small3m | 4×4×256 | 3,3 M | 3,52 M | 4750 | 1,1338 | 1,082 | 0,052 | +0,113 | 4,7 |
| deep21m | 12×6×384 | 21,4 M | 3,52 M | 5000 | 1,0012 | 0,756 | 0,246 | −0,020 | 24,2 |
| wide25m | 8×8×512 | 25,4 M | 3,52 M | 4500 | 1,0047 | 0,771 | 0,233 | −0,016 | 24,1 |
| frac10 | a tanítófejezetek 10%-a | 10,8 M | 0,38 M | **1000** | 1,4163 | 1,024 | 0,393 | +0,395 | 12,2 |
| frac30 | 30% (≈ tiny Shakespeare) | 10,8 M | 1,08 M | 2500 | **1,1933** | 0,874 | 0,319 | +0,172 | 12,2 |
| frac60 | 60% | 10,8 M | 2,13 M | 4750 | 1,0646 | 0,819 | 0,246 | +0,044 | 12,2 |

(A `frac` futások train lossa a saját, kisebb tanítószövegükön mérve. Mind ugyanazzal a beállítással futott:
dropout 0,2, 5000 lépés; a legjobb checkpoint mentése korai leállításként működött.)
- **Várakozás és valóság:**
  - *small3m +0,08* → **+0,113**: rosszabb a vártnál. A rés csak 0,05: a kis modell alultanul, nem az adat
    a korlátja.
  - *A nagyok csak kicsit jobbak, korábbi legjobb lépéssel* → kicsit jobbak (−0,020 / −0,016), de a legjobb
    lépés **nem** lett korábbi: a mély modell val lossa a végéig csökkent, a rés viszont 0,25-ra nőtt.
    Kétszeres méret ≈ kétszeres idő ≈ ugyanaz a nyereség, mint a kétszer hosszabb tanítás (steps10k: −0,022,
    24,4 perc). Ennél a számításmennyiségnél mindegy, hogy a pluszt méretre vagy lépésre költjük.
  - A mély (12 réteg) hajszállal jobb, mint a széles (8×512) – a különbség 0,0035, kb. 4× a zaj: gyenge jel.
  - *frac30 ~1,15–1,25* → **1,193**: talált.
- **Az 1. kérdés válasza – miért ilyen alacsony a loss?** Kb. ugyanannyi tanítószövegnél (1,08 M vs ~1 M
  karakter) ugyanez a modell a Bibliára 1,19-et ad, Shakespeare-re (Karpathy) 1,47-et. A szöveg hatása tehát
  **≈ 0,28 nat**, az adatmennyiségé (1,08 M → 3,52 M karakter) **≈ 0,17 nat**. Mindkettő számít, de a nagyobb
  rész a szöveg egységessége (és a magyar helyesírás olcsó betűi) – a megérzés jó volt.
  Fenntartás: más nyelv, és Karpathy validációja a szöveg összefüggő vége, a miénk véletlen fejezetek.
- **Adatmennyiség – csökkenő hozam:** 0,38 M → 1,42; 1,08 M → 1,19; 2,13 M → 1,06; 3,52 M → 1,02. Minden
  duplázás kevesebbet hoz (kb. −0,2, −0,13, −0,04 → a görbe laposodik). A teljes adaton ez a modell
  5000 lépés alatt még nem kezd magolni; a 10%-on már az 1000. lépés után igen: a train 0,09-ig esik
  (gyakorlatilag kívülről tudja a 107 fejezetet), a val közben 2,69-ig nő.
- **Pozíció szerint (val, Δ az alapmodellhez):**

  | futás | 0 | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64–127 | 128–255 |
  |---|---|---|---|---|---|---|---|---|---|
  | small3m | +0,001 | +0,032 | +0,023 | +0,049 | +0,082 | +0,090 | +0,108 | +0,113 | +0,123 |
  | deep21m | +0,003 | −0,028 | −0,001 | −0,006 | −0,023 | −0,014 | −0,020 | −0,022 | −0,020 |
  | wide25m | −0,002 | −0,007 | +0,001 | +0,000 | −0,009 | −0,008 | −0,016 | −0,021 | −0,016 |
  | frac10 | +0,066 | +0,148 | +0,173 | +0,248 | +0,343 | +0,351 | +0,394 | +0,400 | +0,415 |
  | frac30 | +0,022 | +0,041 | +0,077 | +0,093 | +0,137 | +0,150 | +0,169 | +0,177 | +0,182 |
  | frac60 | +0,007 | −0,002 | +0,013 | +0,024 | +0,031 | +0,036 | +0,039 | +0,047 | +0,046 |

  Ugyanaz a kép, mint az 1–3. csoportnál: a különbségek a hosszú előzménynél keletkeznek. Feltűnő a `frac10`:
  a görbéje 8 karakter után szinte vízszintes – kevés adatból a modell a hosszú előzményt nem tudja
  általánosítható módon használni, csak bemagolni (ott a legnagyobb a rés: 0,41).
- **Következtetés:** a nagyobb modell és a hosszabb tanítás azonos áron azonos nyereséget hoz; a
  korlátot most a számítás adja, nem az adat (a teljes adaton nincs korai túltanulás). A 2. körben az
  alapmodell marad az összehasonlítási alap; a „legjobb recept” jelöltje bővül: mély modell + dropout 0,1
  + hosszabb tanítás – ennek a túltanulását érdemes majd figyelni.

## 6–9. csoport – 2. kör

(`uv run scripts/13_compare.py --groups 0,6,7,8,9`; ábra: `outputs/position_groups06789.png`).
Két új mérőszám, mindkettő a régi futásokra is visszamérve (`13_compare.py --refresh`):
- **csúszóablakos loss** (`val_sliding`): az ablak a kontextus 1/8-ával lép, így minden karakter legalább
  7/8 kontextust lát előzményként (T = 256-nál ≥ 224 karaktert). Ez azt méri, mire képes a modell, ha
  mindig van elég előzmény – a különböző kontextushosszú modellek csak így vethetők össze. Az alapmodell
  így **0,972** (1,40 bit/karakter): a pontos kiértékelésben a karakterek átlagosan csak fél kontextust láttak.
- **verszöveg-loss** (`val_verse`): csak a versek szövegének karakterein (a fejléc, a versszám és a
  sortörés kimarad; a B formában a karakterek 3,9%-a). A három formában betűre ugyanaz a 391 469 karakter,
  ezért az A/B/C formák csak ezen hasonlíthatók össze.

A Δ itt a 3 seed átlagához mérve (zaj: szórás 0,0008 / 0,0011 / 0,0012, terjedelem kb. 0,002):

| futás | változás | leg. lépés | val | Δ val | csúszó | Δ csúszó | vers | Δ vers | rés | ms/lépés |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt10m | alapmodell (T = 256, 64 × 256) | 5000 | 1,0210 | | 0,9718 | | 1,0036 | | 0,132 | 146 |
| ctx128 | kontextus 128 (128 × 128) | 5000 | 1,0631 | +0,041 | 1,0011 | **+0,028** | 1,0195 | +0,015 | 0,133 | 132 |
| ctx512 | kontextus 512 (32 × 512) | 4750 | 1,0055 | −0,016 | 0,9739 | **+0,001** | 1,0064 | +0,001 | 0,115 | 169 |
| gelu | GELU a ReLU helyett | 5000 | 1,0158 | −0,006 | 0,9664 | **−0,007** | 0,9980 | −0,007 | 0,157 | 146 |
| tied | súlymegosztás | 5000 | 1,0212 | −0,001 | 0,9724 | −0,001 | 1,0041 | −0,001 | 0,133 | 146 |
| formatA | A forma (versek, számok nélkül) | 5000 | 1,0323 | (más szöveg) | 0,9950 | (más szöveg) | 0,9999 | **−0,005** | 0,141 | 146 |
| formatC | C forma (fejezet = egy sor) | 5000 | 1,0309 | (más szöveg) | 0,9934 | (más szöveg) | 1,0006 | **−0,004** | 0,142 | 146 |
| bf16 | bfloat16 vegyes pontosság | 5000 | 1,0210 | −0,001 | 0,9714 | −0,002 | 1,0032 | −0,002 | 0,132 | **89** |

- **Várakozás és valóság:**
  - *ctx128: +0,01–0,02* → **+0,028**: rosszabb a vártnál. Rövid előzménynél (1–31. pozíció) jobb, mint az
    alapmodell – ott négyszer annyi tanítópéldát kap egy lépésben –, de a 64–127. pozíción már rosszabb
    (1,005 vs 0,993), és 128 fölé nem lát.
  - *ctx512: legfeljebb −0,01* → **+0,001, vagyis semmi**. A pontos val (−0,016) csak azért jobb, mert ott
    több karakter lát hosszú előzményt – ezért kellett a csúszóablakos mérés. Pozíciónként: a 256–511.
    pozíción 0,973, ez jobb, mint amit az alapmodell bárhol elér (0,982) – a 256 karakteren túli előzmény
    tehát *segít*. Csakhogy azonos pozíción az 512-es modell rosszabb (128–255.: 0,989 vs 0,982), mert
    lépésenként fele annyi sorozatból tanul. A kettő kioltja egymást. Ennél a modellnél és adatnál a 256 elég.
  - *GELU ±0,005* → **−0,006 / −0,007**, mindhárom mércén egyformán, kb. 3× a zaj terjedelme: kicsi, de
    valódi nyereség. A rés is nagyobb (0,157): a GELU-s modell jobban illeszkedik – a tanítószövegre is.
  - *Súlymegosztás ~0* → **−0,001**: zaj. 90 tokenes szótárnál 34 560 paraméter (0,3%) – lényegtelen.
  - *Forma ±0,01, C talán hajszállal jobb* → az A és a C **egyaránt kb. −0,005** a verseken, egymástól
    nem különböznek. Két lehetséges ok: (1) a B forma tanítószövegének 3,9%-a szerkezet, az A/C-é 0,8%,
    tehát ugyanannyi lépés alatt kb. 3%-kal több verszöveget látnak; (2) nem kell kapacitást a fejlécekre
    és a számokra költeni. A kettőt ez a kísérlet nem választja szét. A B szerkezete tehát kb. 0,005-be kerül.
  - *bfloat16: kicsi vagy semmi gyorsulás, loss ±0,005* → **1,64× gyorsabb** (146 → 89 ms/lépés,
    12,2 → 7,4 perc), a loss gyakorlatilag azonos (−0,001 / −0,002). Itt tévedtem: a Mac GPU-ja a
    bfloat16-ot jól kezeli. Ez a legnagyobb gyakorlati nyereség a 2. körben.
- **A C formájú modell folyó szöveget ír** (T = 0,8): *„És monda Isten: Vétkeztem, szerezz ilyen
  városomra. Az Emoreusok királyával pedig monda: Menj el…”* – versszám és sortörés nélkül. Ugyanez
  elérhető az alapmodellel is, tanítás nélkül: `10_generate.py --plain` elrejti a versszámokat és a
  fejléceket (a modell ugyanúgy generálja őket, csak nem látszanak).
- **Következtetés a 10. csoporthoz:** marad a 256-os kontextus és a B forma; a GELU és a bfloat16
  bekerül; a súlymegosztás nem számít. A bfloat16-tal a mély modell 10 000 lépése is elfér kb. fél órában.

## 10. csoport – a „legjobb recept”

(`uv run scripts/13_compare.py --groups 0,2,4,7,10`; ábra:
`outputs/loss_deep21m_recipe_d02_recipe_d01.png`). Mindkét futás: 12 réteg, GELU, bfloat16, 10 000 lépés;
csak a dropout különbözik. Várakozás (előre leírva): `recipe_d02` pontos val 0,978–0,988, csúszó 0,93–0,94;
`recipe_d01` ugyanannyi vagy legfeljebb 0,01-gyel rosszabb.

| futás | leg. lépés | val | csúszó | vers | train (végén) | val (végén) | perc |
|---|---|---|---|---|---|---|---|
| steps10k (6 réteg, 10k) | 8500 | 0,9992 | 0,9500 | 0,9810 | 0,77 | 1,00 | 24,4 |
| deep21m (12 réteg, 5k) | 5000 | 1,0012 | 0,9518 | 0,9831 | 0,76 | 1,00 | 24,2 |
| recipe_d02 | **3750** | **1,0197** | 0,9692 | 1,0008 | 0,44 | 1,13 | 29,7 |
| recipe_d01 | **3000** | **1,0398** | 0,9932 | 1,0251 | 0,24 | 1,46 | 29,7 |
| recipe5k (ua., 5000 lépés) | 5000 | **1,0112** | 0,9654 | 0,9970 | 0,72 | 1,01 | 14,8 |

- **A várakozás nagyot tévedett:** a recept nem a legjobb lett, hanem alig jobb az alapmodellnél (d02), illetve
  rosszabb nála (d01). A hatások nemhogy nem adódtak össze, hanem *kioltották* egymást.
- **Mi történt?** A görbén jól látszik: a 21 M-es modell a teljes adaton kb. 3500–4000 lépés (≈ 16–18-szori
  végigolvasás) után kezd magolni. A 10 000 lépéses koszinuszos ütemezésben ekkor a tanulási ráta még magas
  (7,4·10⁻⁴), a „lehűlés” csak jóval később jönne – addigra a val loss már emelkedik. A legjobb checkpoint
  tehát egy *lehűtetlen* modell. Azonos lépésnél (3750) a két 12 rétegű modell train lossa azonos (0,82),
  de a deep21m val lossa 1,010 (lr 2,4·10⁻⁴), a receptté 1,021 (lr 7,4·10⁻⁴): **a lehűlés kb. 0,01-et ér**.
  Ezt a pozíciók szerinti bontás is mutatja: a recept a rövid előzményű jóslásban (0–7. pozíció) +0,02–0,03-mal
  rosszabb az alapmodellnél – a „zajos”, lehűtetlen súlyok ott látszanak.
- **Dropout 0,1:** a túltanulás még korábban (3000. lépés) és sokkal erősebben indul; a végén a train 0,24,
  a val 1,46 – a modell jórészt kívülről tudja a tanítószöveget. Nagy modellnél a dropout nem fék, hanem kötél.
- **Tanulság:** a 4–5. csoport következtetése („a korlátot a számítás adja, nem az adat”) *külön-külön* igaz
  volt: a 10 M-es modell 10 000 lépésig, a 21 M-es 5000 lépésig nem magol. *Együtt* viszont a modell elér az
  adat korlátjához: 21 M paraméter × 46-szori végigolvasás már sok 3,5 M karakterhez. A kísérleteket nem
  lehet egyenként optimalizálni és utána összerakni; a méret, a hossz és a regularizálás együtt hangolandó.
- **Javított recept, 5000 lépéssel (`recipe5k`)** – várakozás: 0,995–1,000, csúszó 0,945–0,950. Valóság:
  **1,0112 / 0,9654**, vagyis *rosszabb*, mint a mély modell GELU és bfloat16 nélkül (deep21m: 1,0012 / 0,9518).
  A túltanulás itt sem tűnt el: a val loss 4000 lépés után megállt (1,012–1,014), a rés 0,297 (deep21m: 0,246),
  a train loss alacsonyabb (0,72 vs 0,76). A GELU a 10 M-es, még nem túltanuló modellnél javított, mert jobban
  illeszkedik – a 21 M-es, az adat határán járó modellnél ugyanez a jobb illeszkedés már túltanulás.
  *Fenntartás:* a deep21m-hez képest két dolog változott (GELU és bfloat16), ezért ez a magyarázat valószínű, de
  nem bizonyított; a bfloat16 a 10 M-es modellnél semleges volt. Egy „12 réteg + bfloat16, ReLU” futás választaná szét.
- **A 7. fázis eddigi legjobbja tehát a két egyszerű változtatás:** 10 000 lépés (0,999 / 0,950) és 12 réteg
  (1,001 / 0,952). Minden kombináció rosszabb lett – ennyi adatnál ennyi a modell.

---

← [6. fázis – Generálás](6-generation.md) · [Fázisok](README.md) · [8. fázis – Tokenizálók](8-tokenizers.md) →
