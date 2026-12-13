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
| 2 | Tokenizálás: karakterszintű kódoló/dekódoló | ✅ kész |
| 3 | Bigram alapmodell, tanítási ciklus, loss | ✅ kész |
| 4 | Self-attention lépésről lépésre → transformer blokk | ✅ kész |
| 5 | Tanítás élesben: AdamW, kiértékelés, checkpoint, dropout | ✅ kész |
| 6 | Generálás: temperature, top-k, top-p, kezdőszöveg; mérések | ✅ kész |
| 7 | Kísérletek: modellméret, kontextus, adatforma (A/B/C), hosszabb tanítás, GELU, súlymegosztás, bfloat16 | ✅ kész (7a, 1–10. csoport) |
| 8 | Tokenizálók: ábécé, szótag, saját BPE (512/1024/2048), összevetés bit/karakterben; BPE-dropout | ✅ kész (8a, 8b) |
| 9 | Generálás TypeScriptben, böngészőben: saját forward, KV-cache, felület | ✅ kész (9a, 9b, 9c) |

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

### 2. fázis
- **Közös kód a `gaspar/` csomagban** (`tokenizer.py`, `data.py`), a `pyproject.toml`-ban telepíthető csomagként.
  A modell és a tanítási ciklus mindig a szkriptben marad, hogy egy fájlból látható legyen, mi történik.
- **A szótár csak a tanítószövegből épül**; a szkript ellenőrzi, hogy a validációban nincs ismeretlen karakter.
- **Rendezett karakterlista → determinisztikus ID-k** (`\n` = 0, szóköz = 1, …, a magyar ékezetesek a `z` után,
  mert a rendezés Unicode-kódpont szerinti). Mentve: `data/prepared/vocab.json`.
- **Tokenek binárisan, `uint8`-ként** (`train.bin`, `val.bin`), mert a szótár < 256. BPE-nél `uint16` kell majd.
- Oda-vissza ellenőrzés (`decode(encode(x)) == x`) a teljes szövegen: rendben.

### 3. fázis
- **Számolt alapvonalak** (`04_baselines.py`): egyenletes, unigram, bigram +1 simítással.
  A 8100 lehetséges karakterpárból 6232 soha nem fordul elő → simítás nélkül végtelen lenne a val loss.
- **Neurális bigram** (`05_bigram.py`): `nn.Embedding(90, 90)`, 8100 paraméter, AdamW, lr 1e-2,
  batch 32, block 8, 5000 lépés. A számolt bigramhoz konvergál, a megtanult táblázat sorai szinte azonosak.
- **Kezdő loss 4,94, nem 4,50:** a standard normális kezdőértékek miatt az eloszlás már az elején sem egyenletes.
  Később (transformer) ezt kisebb kezdőértékekkel javítjuk.
- **CPU vs. GPU:** ennél a kis modellnél a CPU 2,5× gyorsabb (0,40 vs. 1,01 ms/lépés),
  mert a GPU-ra küldés költsége nagyobb, mint a nyereség. Mindkét eszközön ugyanazok a loss-értékek
  (a véletlenszám-generátor a CPU-n fut).

### 4. fázis
- **4a – a figyelem matematikája** (`06_attention_math.py`, tanítás nélkül):
  - A múlt átlaga ciklussal, alsó háromszögmátrixszal és maszkolt softmax-szal: mindhárom azonos.
    A softmaxos alakban a súlyok tetszőleges pontszámokból jöhetnek → ezt tanulja a self-attention.
  - Egy fej: query („mit keresek?”), key („mit kínálok?”), value („ezt adom át”); pontszám = q·k,
    ok-okozati maszk (nincs jövőbe nézés), soronként 1-re összegződő súlyok.
  - Skálázás: var(q·k) ≈ d (4 → 4,0; 256 → 255), 1/√d-vel ≈ 1. Skálázás nélkül d = 256-nál a softmax
    legnagyobb súlya átlagosan 0,93 (majdnem egy-forró), skálázva 0,36.
  - Pozíció: beágyazás nélkül az „És monda Isten” és a betűinek keveréke az utolsó pozíción
    azonos kimenetet ad → a figyelem a sorrendre vak, ezért kell a pozíció-beágyazás.
- **4b – transformer lépcsőnként** (`07_transformer.py --stage 0..6`): C = 128, kontextus 128, 4 fej, 4 blokk,
  batch 32, 5000 lépés, AdamW lr 1e-3, GPT-2-stílusú kezdőértékek (normális, 0,02 szórás) → kezdő loss ≈ ln 90.
  - **1 → 2. lépcső:** 4 fej × 32 ugyanannyi paraméter, mint 1 fej × 128, mégis 2,36 → 2,13. Pusztán a szerkezet hozza.
  - **4. lépcső (4 blokk, maradék és normalizálás nélkül) megreked 3,31-en = pontosan az unigram loss.**
    A kimenet nem függ a bemenettől, a modell csak a karaktergyakoriságot tanulja meg. Mérés kezdéskor:
    a jel szórása blokkonként ~100×-osára zsugorodik (2,8e-2 → 1,0e-9). Ellenpróba a PyTorch alapértelmezett
    kezdőértékeivel: ugyanúgy 3,31. Tanulság: mély háló maradék kapcsolat nélkül nem tanítható.
  - **5. lépcső (reziduális kapcsolatok):** 3,31 → 1,43 – a legnagyobb ugrás.
  - **6. lépcső (LayerNorm):** 1,29. Train 1,24 vs. val 1,29: megjelenik a túltanulás eleje → 5. fázis, dropout.
  - **CPU vs. GPU** (6. lépcső): GPU 17 ms/lépés, CPU 38 ms/lépés → ennél a méretnél már a GPU nyer (2,2×).
  - **Figyelemtérkép** (`--plot-attention`, `outputs/attention_stage6.png`): az 1. rétegben helyi, átlós
    (előző karakterek) fejek; a 2. réteg 1. fejénél egy szó minden karaktere ugyanarra a pozícióra, a szó előtti
    részre figyel („szókezdet-fej”); a 2. réteg 3. feje élesen az előző karakterre figyel.
  - Generált szöveg (6. lépcső): versszámok, *És*, *az Isten*, *fejedelme*, *Roboámnak*, *szolgák*; értelem nincs.

### 5. fázis
- **Tiszta modell a csomagban** (`gaspar/model.py`): `GPTConfig` + `GPT`, kötegelt figyelem (egy `qkv` réteg,
  a fejek külön tenzordimenzióban), dropout négy helyen, opcionálisan beépített figyelőfüggvény (`sdpa`).
- **Ellenőrzések** (`08_train.py`):
  - `--check-attention`: a kézi és a beépített figyelem azonos (logit-eltérés 2·10⁻⁶, loss 6 tizedesig egyezik).
    MPS-en a beépített nem gyorsabb (144 ms/lépés mindkettő).
  - `--overfit-batch`: egyetlen adag 300 lépés alatt 4,53 → 0,0035, tehát a modell képes tanulni.
  - 6. lépcső beállításaival az új kód val loss-a 1,280 (a 07-es 1,286 mellett) → az átírás helyes.
    A kötegelt fejek miatt gyorsabb is: 9 ms/lépés a korábbi 14 helyett.
- **Éles tanítás** (`gpt10m`): 6 réteg, 6 fej, C = 384, kontextus 256, dropout 0,2, batch 64,
  5000 lépés (≈ 23 epoch), lr 1e-3 → 1e-4 (200 lépés bemelegítés + koszinusz), weight decay 0,1 (csak 2D),
  AdamW β2 = 0,99, gradiens-vágás 1,0. 10,8 M paraméter, 12,2 perc tanítás (146 ms/lépés).
  - **Eredmény: val 1,019 (1,47 bit/karakter)**, train 0,890.
  - A val loss a végéig csökkent (a legjobb checkpoint az utolsó), de egyre lassabban; a train–val rés
    1000 lépésnél 0,02, a végén 0,13 → a modell egyre többet magol be, de még nem romlik a validáción.
  - Checkpointok: `checkpoints/gpt10m/best.pt` (43 MB), `last.pt` (130 MB, optimalizálóval).
  - Minta: *„19 Azután elküldé Ábrahám Mózest a hatalmat, és vele Mózes a törvényeket, Izráel fiait, a miképen
    cselekedett vala az Úr …”* – szinte csak valódi szavak, hihető mondatszerkezet, értelem nincs.

### 6. fázis
- **Mintavétel** (`gaspar/model.py`, `sampling_probs`): temperature → top-k → top-p sorrendben; T = 0 a mohó
  dekódolás. A húzás a CPU-n történik, így ugyanaz a seed minden eszközön ugyanazt adja.
  A `generate_stream` tokenenként adja vissza a szöveget (folyamatos kiírás).
- **Betöltés** (`gaspar/checkpoint.py`, `load_model`): a checkpointban lévő konfigurációból és szótárból.
  A régi minta ugyanazzal a seeddel betűre visszajön → a betöltés és a mintavétel helyes.
- **`10_generate.py`**: folyamatos kiírás; `--compare` (több T egymás alatt); `--explain N` (lépésenként
  a 5 legvalószínűbb jelölt, p(T=1) és p(húzás), entrópia, a kihúzott karakter).
  - T = 0: hurokba fut (*„Miért vetetted el a te szolgádat?”* háromszor). T = 1,3: kitalált szavak (*Fiúmítsad*).
  - `--explain`: a modell szóhatáron bizonytalan (3,5–4,2 bit), szó belsejében szinte biztos (0,05–0,4 bit).
    Szűrés nélkül a ritka jelöltek is kihúzhatók (egy lépésben 0,7%-os *ő*); top-p 0,9 mellett a szóhatáron
    90 helyett 10 jelölt marad, a biztos helyeken 1.
- **`11_sampling_analysis.py`** (eredmény: `outputs/sampling_gpt10m.log` / `.json`):
  - **Kalibráció:** a val loss minimuma **T ≈ 1,15–1,2**-nél van (1,0117 a T = 1 melletti 1,0210 helyett), a train lossé
    T ≈ 1,05-nél. A modell a nem látott szövegen **túl magabiztos** – a túltanulás másik arca. A T < 1 tehát nem
    jobb jóslás, hanem a szebb szöveg választása a változatosság helyett.
  - **Bemagolás: alig van.** A generált szöveg szó szerinti egyezése a tanítószöveggel *kisebb*, mint egy valódi,
    nem tanult (validációs) bibliai szövegé (leghosszabb egyezés 34–63 vs. 79 karakter; ≥50 karakteres
    egyezés 0–1,1% vs. 5,4%). A vers első 20 karaktere után a modell egyetlen verset sem folytat szó
    szerint, a tanító fejezetekből sem (egyező előtag átlagosan 3,8 vs. 2,2 karakter). A 0,13-es train–val
    rés tehát nem szöveg-bemagolás, hanem finomabb statisztikai túlillesztés.
  - **Szerkezet:** versszámok sorrendje 88–100% (kis mintán); üres sor után 50/50 helyes formájú fejezetcím,
    49/50 létező könyvnév, 45/50 létező fejezetszám, utána mindig az 1-es vers. Kitalált könyv:
    *„János apostol első levele a filippibeliekhez”*.
  - **Sebesség** (256 karakteres kontextus, KV-cache nélkül): CPU 157 kar./s, MPS 550 kar./s egy sorozattal;
    32 sorozattal CPU 209, MPS 1836 kar./s. A GPU már egy sorozatnál is nyer (a várakozással szemben).
    KV-cache-sel minden lépésben csak az új pozíciót kellene számolni a teljes 256 helyett → 9. fázis.

### 7. fázis
- **Módszer:** egyszerre egy változtatás a `gpt10m`-hez képest; előre leírt várakozás; zajszint mérése;
  összehasonlítás a **teljes validációs szövegen**, egymást nem átfedő 256-os ablakokban (`gaspar/evaluate.py`),
  nem a tanítás közbeni 100 véletlen adagos becslésen.
- **Eszközök:** `gaspar/experiments.py` (a kísérletek listája), `12_experiments.py` (futtató: átugorja a
  kész futásokat, a megszakadtat folytatja, a végén törli a `last.pt`-t), `13_compare.py` (táblázat, zajszint,
  pozíció szerinti loss ábrája). A `08_train.py` a tanítás végén `summary.json`-t ír.
- **7a – az alapmodell pontosan:** val **1,0210** (a becslés 1,0188 volt), train 0,8893, rés 0,132.
- **7a – loss a kontextuson belüli pozíció szerint** (`outputs/position_gpt10m.png`, val, sávátlagok):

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
- **1–3. csoport** (`uv run scripts/13_compare.py --groups 0,1,2,3`, teljes val, legjobb checkpoint):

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

- **A folytatás terve (két körben)** – a várakozásokat a futások *előtt* írtuk le:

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

- **4–5. csoport – 1. kör** (`uv run scripts/13_compare.py --groups 0,4,5`; ábrák: `outputs/position_groups045.png`,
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

- **6–9. csoport – 2. kör** (`uv run scripts/13_compare.py --groups 0,6,7,8,9`; ábra: `outputs/position_groups06789.png`).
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

- **10. csoport – a „legjobb recept”** (`uv run scripts/13_compare.py --groups 0,2,4,7,10`; ábra:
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

### Loss-létra (validáció, karakterszint, B forma)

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

### 8. fázis

- **8a – A tokenizálók elkészítése és elemzése** (`uv run scripts/14_tokenizers.py`, napló: `outputs/tokenizers.log`).
  Kód: `gaspar/tokenizer.py` (közös alap: a szótár szövegdarabok listája, a dekódolás összefűzés, így a
  kódolás veszteségmentes – a teljes korpuszon ellenőrizve). Előzetes darabolás a szótagnál és a BPE-nél
  azonos: szó a szó előtti szóközzel (`␣Isten`), számjegysor, egyéb karakter; tokenek szóhatáron át nem
  keletkeznek. A tokenizált adat: `data/tok_<név>/` (uint16, `meta.json`-ban a karakter- és tokenszám).

  | név | szótár | val token | kar./token | egykarakteres tokenek | ritka (< 10×) | batch a 8b-ben |
  |---|---|---|---|---|---|---|
  | char | 90 | 407 215 | 1,00 | 100% | 3 | 64 |
  | alpha | 109 | 394 752 | 1,03 | 96,8% | 9 | 62 |
  | syl1024 | 1024 | 190 730 | 2,14 | 39,0% | 3 | 30 |
  | syl2048 | 2048 | 165 780 | 2,46 | 23,7% | 3 | 26 |
  | bpe512 | 512 | 181 593 | 2,24 | 30,5% | 10 | 29 |
  | bpe1024 | 1024 | 152 531 | 2,67 | 23,8% | 17 | 24 |
  | bpe2048 | 2048 | 131 629 | 3,09 | 21,1% | 48 | 21 |

  - **Tömörítés:** azonos szótárméretnél a BPE tömörebb (1024: 2,67 vs 2,14 kar./token), mert szabadon
    választhat egységet; a szótag kötött határai miatt kevésbé. A tanítószövegben 7 287 féle szótag van:
    az 1024-es szótár a validáció szótag-előfordulásainak 90,2%-át, a 2048-as 96,8%-át fedi le.
  - **A BPE újra felfedezi az ábécét:** az *sz* a 4., a *gy* a 10., a *cs* a 49., a *ny* a 123. összevonás;
    a ritkábbak később (*zs* 166., *cz* 202., *ty* 209., *ly* 416.), a *dz* soha. Az első 40 összevonás
    zöme szókezdet (`␣a`, `␣m`, `␣az`, `␣és`, `␣meg`) és gyakori betűpár; a *nak* már a 25.
  - **Toldalékok önálló tokenként (bpe2048):** *nak* 25., *nek* 44., *ett* 77., *ség* 102., *ott* 105.,
    *ság* 118., *ben* 124., *ban* 157. … *nél* 1235.; a *höz* nincs. A BPE tehát a gyakori toldalékokat
    megtalálja, de a magánhangzó-harmónia párjait (*ban/ben*, *nál/nél*) egymástól függetlenül, különböző
    gyakorisággal tanulja.
  - **Jellemző bontások** (szótag 2048 / BPE 1024 / BPE 2048):
    *asszonyoknak* → `as|szo|nyok|nak` / `asszony|oknak` / `asszony|oknak`;
    *igazságot* → `i|ga|zsá|got` / `igaz|ságot` / `igaz|ságot`;
    *megértették* → `me|gér|tet|ték` / `meg|ért|ett|ék` / `meg|ért|ették`;
    *házaitokban* → `há|za|i|tok|ban` / `ház|ait|ok|ban` / `ház|ait|okban`;
    *királylyal* → `ki|rály|l|y|a|l` / `király|ly|al` / `király|ly|al`.
    A BPE magától morfémahatárokat talál (*igaz|ság*, *meg|ért*), ahol a hangtani szótagolás téved; a régies
    toldalékos kettőzés (*király-lyal*) viszont mindkettőnek ritka – a szótagnál betűkre esik szét.
  - **Nagybetűk:** a BPE-ben a ` Legyen` `␣L|egyen` lesz – a nagybetűs szókezdet ritka, ezért levágja, és
    a szó többi része a kisbetűs alakokból ismert tokenekre bomlik. A szótagnál `␣Le|gyen`.
  - **A 8b beállítása:** azonos modell (6×6×384), kontextus 256 token, 5000 lépés, bfloat16, és lépésenként
    azonos karakterszám (64 × 256 = 16 384) – a batch méretét a tömörítéshez igazítjuk (utolsó oszlop).
    Így a végigolvasások száma is azonos (≈ 23). Összehasonlítási alap: a `bf16` futás (1,473 bit/karakter).

- **8b – Tanítás és összevetés** (`uv run scripts/13_compare.py --groups 9,11 --baseline bf16`; napló:
  `outputs/experiments_g11.log`). Minden loss **nat/karakter**: a tokenek loss-át összeadjuk, és a lefedett
  karakterek számával osztjuk (`gaspar/evaluate.py`; karakterszinten ez a tokenenkénti loss-szal betűre egyezik).
  Azonos: modell 6×6×384, kontextus 256 token, 5000 lépés, bfloat16, lépésenként 16 384 karakter.

  | futás | param. | kar./token | val (pontos) | Δ | csúszó | **Δ csúszó** | rés | perc |
  |---|---|---|---|---|---|---|---|---|
  | bf16 (karakter) | 10,8 M | 1,00 | 1,0210 | | 0,9714 | | 0,132 | 7,4 |
  | alpha | 10,8 M | 1,03 | 1,0178 | −0,003 | 0,9706 | **−0,001** | 0,126 | 7,2 |
  | syl1024 | 11,5 M | 2,14 | 1,0192 | −0,002 | 0,9975 | **+0,026** | 0,210 | 3,8 |
  | syl2048 | 12,3 M | 2,46 | 1,0245 | +0,004 | 1,0065 | **+0,035** | 0,251 | 3,5 |
  | bpe512 | 11,1 M | 2,24 | 0,9899 | −0,031 | 0,9692 | **−0,002** | 0,190 | 3,7 |
  | bpe1024 | 11,5 M | 2,67 | 0,9976 | −0,023 | 0,9802 | **+0,009** | 0,222 | 3,2 |
  | bpe2048 | 12,3 M | 3,09 | 1,0147 | −0,006 | 0,9981 | **+0,027** | 0,291 | 2,9 |
  | bpe1024_drop (p = 0,1) | 11,5 M | 2,67 | 1,0082 | −0,013 | 0,9912 | **+0,020** | 0,162 | 3,5 |

  - **Melyik mérce?** A pontos (nem átfedő ablakos) kiértékelés szerint a BPE egyértelműen nyer (−0,03), a
    csúszóablakos szerint nem. A különbség ugyanaz a csapda, mint a 6. csoportban: egy 256 tokenes ablakban
    a BPE-modell átlagosan 128 × 2,67 ≈ 340 karakternyi előzményt lát, a karakterszintű csak 128-at. A pontos
    mérés tehát a hosszabb előzményt jutalmazza, nem a tokenizálást. A csúszóablakos mérésben mindenki
    (majdnem) teljes kontextust lát – ez a tisztességesebb összevetés, bár a BPE itt is több karaktert lát
    (≥ 224 token ≈ 600 karakter vs 224); a 6. csoport szerint ez legfeljebb ~0,01-et ér.
  - **Várakozás és valóság** (bit/karakterben, a csúszóablakos Δ alapján; 1 nat = 1,44 bit):
    - *ábécé ±0,01* → **−0,001**: talált, a zajon belül. A kettős betű második jegye már karakterszinten is
      szinte biztos volt – egy tokenbe vonva semmit nem nyerünk.
    - *bpe512 −0,02 … +0,02* → **−0,003**: talált, gyakorlatilag azonos a karakterszinttel.
    - *bpe1024 0 … +0,03* → **+0,013**: talált.
    - *bpe2048 +0,02 … +0,06* → **+0,038**: talált.
    - *szótag 0 … 0,03-mal rosszabb a hasonló méretű BPE-nél* → 1024-nél **0,025**, 2048-nál **0,012** bittel
      rosszabb: talált. A kötött hangtani határok (*há-za-i-tok-ban*, *i-ga-zsá-got*) a modellnek nehezebbek,
      mint a BPE gyakoriság szerinti, sokszor morfémát követő egységei.
    - *BPE-dropout −0,01 … −0,02* → **+0,016**: nem talált. A dropout csökkenti a rést (0,222 → 0,162), de
      ennyi lépés alatt jobban fékez, mint amennyit a túltanulás ellen nyer – ugyanaz a kép, mint a 0,3-as
      dropoutnál a 3. csoportban: a val loss a végén még csökkent, a modell alultanult.
  - **A nagyobb szótár többet magol:** a rés a szótárral nő (0,13 → 0,19 → 0,22 → 0,29). 3,5 M karakterből
    a 2048 tokenből sok ritka (48 token 10-nél kevesebbszer fordul elő), a modell ezekre túlillesztett
    becsléseket tanul. Kis adatnál a kis egység a biztonságosabb.
  - **A gyakorlati nyereség a sebesség:** azonos szövegmennyiség 2–2,5-ször gyorsabban (bpe512: 3,7 perc vs
    7,4), csúszóablakosan azonos minőséggel. A generált szöveg a BPE-modellekből olvasásra összefüggőbbnek
    hat (hosszabb karakteres előzmény), de ez benyomás, nem mérés.
  - **Egy elméleti fenntartás:** a BPE-modell egy adott bontás valószínűségét méri; a szövegnek más bontásai
    is lehetnének, ezek valószínűségét nem adja hozzá. A mért érték így a valódi, karakterenkénti loss felső
    becslése – a különbség jól tanult modellnél kicsi.
  - **Lehetséges folytatás:** azonos *számítással* (nem azonos szövegmennyiséggel) a bpe512 kétszer annyi lépést
    kaphatna, mint a karakterszint; a 2. csoport (10 000 lépés: −0,022) alapján ez nyerhetne. A szótag
    „‹hosszú›” jelölős és LibreOffice-mintás változata a fenti eredmény után kevésbé ígéretes.

#### Ötletek (a 8a előtt írva)
- **Négy tokenizáló összevetése ugyanazzal a modellel, bit/karakterben** – egyre nagyobb egységek:
  karakter → „ábécé-tokenizáló” (a magyar ábécé betűi) → szótag (hangtani egység) → BPE 512 / 1024 (statisztikai egység).
- **Ábécé-tokenizáló:** a magyar ábécé kettős betűi egy tokenként: `cs, dz, gy, ly, ny, sz, ty, zs`, valamint a
  forrás régies `cz`-je (*arcz*, *czím*); `dzs` nem kell (a szövegben 0-szor fordul elő). Mohó, balról jobbra bontás.
  - Előzetes számolás a tanítószövegen: a sorozat csak **3,1%-kal** rövidül (sz 40 015, gy 28 329, ny 12 293,
    ly 10 606, cs 9 312, zs 3 303, cz 2 209, ty 2 201, dz 28).
  - Várható hibák: morfémahatár (*igaz+ság* → hibás *zs*; az *igazság* három leggyakoribb alakja 242-szer),
    hosszú mássalhangzó (*asszony* → s + sz), nagybetűs változatok (*Sz*, *SZ*), ritka tokenek (*dz*).
  - Várakozás: ±0,01 bit/karakter körüli, a zaj határán lévő különbség (a második betű már most is „olcsó”).
- **Szótag-tokenizáló:** a magyar elválasztás szabályai szerint (minden magánhangzó egy szótag; mássalhangzó-
  torlódásból az utolsó kerül át; a kettős betűk egy egységek). Szótár: az 1024 / 2048 leggyakoribb szótag, a
  ritkább szótagok betűkre bomlanak.
  - Előzetes becslés (egyszerű szabályos bontás, kisbetűsítve): 4 673 féle szótag, átlag 2,45 betű, a sorozat a
    karakterszint ~53%-a; az 1024 leggyakoribb szótag a szótag-előfordulások 95%-át, a 2048 a 99%-át fedi le;
    a val szótagjainak csak 0,1%-a ismeretlen (a szavaknak 6,9%-a).
  - Az elválasztás hangtani, nem alaktani: *há-za-i-tok-ban* ↔ *ház-a-i-tok-ban*, a tő hol *ház*, hol *há*.
    Várakozás: a BPE szintje körül vagy kicsit alatta.
  - A szabályos bontás az összetételeknél és igekötőknél téved (*i-ga-zság*, *me-gér-té*). Lehetséges
    mini-kísérlet: szabályos bontás ↔ a LibreOffice magyar elválasztási mintái (összetétel-tudatos).
  - **Veszteségmentesség:** `decode(encode(szöveg)) == szöveg` a teljes korpuszon (próbával ellenőrizve).
  - **Hosszú kettős betűk – az 1908-as helyesírás sajátossága:**
    - Tövön belül rövidítve írja: *asszony, vissza, össze* (`ssz` 2 331-szer), *mennyei, annyira* (`nny` 693).
    - Toldalékhatáron kiírja mindkettőt (a mai helyesírás már rövidít): *királylyal, melylyel* (`lyly` 223),
      *gonoszszal, iszszák* (`szsz` 239), *aranynyal* (`nyny` 139), *arczczal* (`czcz` 42), *nagygyá* (`gygy` 35).
      A régi írásmód tehát jelöli a morfémahatárt, ez a szótagolásnak kedvez (*go-nosz-szal*).
    - Nem következetes: *mellyel* (17) mellett *melylyel*, *öccse* mellett *öcscse*.
    - Ezért az *asz-szony* típusú elválasztás nem lehet dekódolási szabály (ütközne a *gonosz-szal*-lal).
      Alapváltozat: az írott alakot követjük, *as-szony, vis-sza, mes-sze*. Változat: egy „hosszú” jelölő token
      (*a ‹hosszú› szony*), és összevetjük, melyiket tanulja jobban a modell.
- **A BPE első 30 összevonásának vizsgálata:** megtalálja-e magától az ábécé kettős betűit, és mit vesz fel még
  (toldalékok? gyakori szavak?).
- Saját BPE kis szótárral (512 / 1024 / 2048), összevetés a karakterszintű modellel **bit/karakterben**
  (a tokenenkénti loss nem hasonlítható közvetlenül).
- **Bővítés: BPE-dropout / subword regularization** (Kudo 2018, Provilkov és tsai 2020): tanítás közben
  véletlenszerűen kihagyott összevonások, így ugyanaz a szöveg többféle bontásban, keverten jut a modellhez.
  A kihagyási arány (p) néhány értékét kipróbáljuk. Kérdés: segít-e kis adatnál a túltanulás ellen?

### 9. fázis

- **9a – Export és a modell számítása TypeScriptben** (felület még nincs). A modell előre-számítását
  könyvtár nélkül, egyszerű ciklusokkal írtuk meg (`web/src/ops.ts`: lineáris réteg, LayerNorm, softmax,
  ReLU/GELU; `web/src/model.ts`: beágyazás, többfejes oksági figyelem, feed-forward, maradék kapcsolat),
  és a karakter- és a BPE-tokenizálót is (`web/src/tokenizer.ts`). Az exportot a
  `scripts/15_export_web.py` készíti (`web/public/models/<név>/`: `manifest.json`, `weights.bin` float32-ben,
  valamint próbaadatok). A tesztek Node beépített tesztfuttatójával, fordítás nélkül futnak (`cd web && npm test`).

  | ellenőrzés | steps10k (karakter) | bpe512 |
  |---|---|---|
  | logitok 64 tokenre: legnagyobb eltérés a PyTorch-tól | 1,1·10⁻⁵ | 1,2·10⁻⁵ |
  | azonos legvalószínűbb token | 64/64 | 64/64 |
  | mohó generálás (60 token) | azonos | azonos |
  | tokenizálás a teljes val-szövegen (Python val.bin-nel) | azonos (6 ms) | azonos (62 ms) |
  | sebesség KV-cache nélkül | 3,6 token/s | 4,7 token/s |

  - Az eltérés (10⁻⁵) a kerekítésből jön: a JS a szorzatösszegeket 64 bites számként gyűjti, a PyTorch
    32 bitesként. A logitok nagysága ~19, tehát a relatív eltérés ~10⁻⁶ – a modell ugyanaz.
  - A mohó (T = 0) generálás a BPE-modellnél ismétlésbe fut (*„és a te beszédedet megtartod, és a te
    beszédedet megtartod…”*) – ez a mohó dekódolás ismert hibája, ezért kell a mintavétel (6. fázis).
  - Sebesség: egy 64 tokenes előre-számítás ~0,4 s (≈ 3,4 GFLOP/s egy szálon). KV-cache nélkül minden új
    tokennél az egész eddigi szöveget újraszámoljuk – ezt javítja a 9b.

- **9b – KV-cache, mintavétel, böngészős felület** (`npm --prefix web run dev` → http://localhost:5173).
  - **KV-cache** (`web/src/model.ts`, `forwardCached`): a korábbi tokenek kulcs- és értékvektorai (K, V)
    nem változnak, ezért rétegenként eltároljuk őket, és új tokennél csak egyetlen sort számolunk végig.
    A logitok bitre azonosak a gyorsítótár nélküli számításéval; a sebesség Node-ban **3,6–4,7 → 129–146
    token/s** (~35×), a böngészőben ~65 token/s (a rajzolással együtt).
  - **A 256-os ablakon túl** (`web/src/generate.ts`): a pozíció-beágyazás miatt az ablak csúszásakor minden
    tárolt K, V érvényét veszti. A Python minden tokennél elölről számolja az utolsó 256-ot (pontos, lassú);
    itt betelt ablaknál csak az utolsó 128 tokent tartjuk meg, és arra építjük újra a gyorsítótárat. A modell
    így 128–256 tokennyi előzményt lát – a 7. fázis szerint 128 után az előzmény már alig javít.
  - **Mintavétel** (`web/src/sampling.ts`): temperature → top-k → top-p, ugyanúgy, mint a Pythonban, és
    egy seedelhető véletlenszám-generátor (mulberry32). A húzások a PyTorch-éval nem egyeznek (más generátor),
    ezért az egyezést T = 0-nál ellenőrizzük.
  - **Felület** (`web/index.html`, `web/src/main.ts`): modellválasztó (`web/public/models/index.json`),
    kezdőszöveg, csúszkák (temperature, top-k, top-p, hossz), seed, folyó szöveg mód (a `--plain` megfelelője),
    tokenhatárok színezése (BPE-nél látszik, mekkora egységekben ír a modell), és a „Mit lát a modell?”
    panel: lépésenként a 10 legvalószínűbb jelölt (T = 1-nél és a húzáskor), a bizonytalanság bitben és a
    kihúzott token. A számolás a fő szálon fut, minden token után visszaadva a vezérlést a böngészőnek.
  - **Tesztek:** 13 teszt (`cd web && npm test`): logitok, mohó generálás gyorsítótárral és anélkül,
    600 token a 256-os ablakon túl, tokenizálás, mintavétel. Típusellenőrzés: `npm --prefix web run typecheck`.
- **9c – Élő figyelemtérkép** (a felület „Hová figyel a modell?” panelje).
  - **A súlyok:** a TS-figyelem softmax utáni súlyait egy választható `record` tömb rögzíti az utolsó tokenre,
    mind a 36 fejre. Ellenőrzés: az export a kézzel írt PyTorch-figyelemmel (a beépített `sdpa` nem adja vissza
    a súlyokat) kiírja a próbaszöveg utolsó pozíciójának súlyait (`test_attention.bin`); a TS-é legfeljebb
    **6,6·10⁻⁷**-nel tér el, a sorösszegek 1-től 3·10⁻⁸-nal.
  - **A panel:** 6 × 6-os rács (réteg × fej), cellánként az utolsó 48 pozíció súlya csíkként, alatta az átlagos
    figyelési távolság (↶); kattintásra a kiválasztott fej (vagy a réteg átlaga) színezi a szöveget; generálás
    után egy token fölé víve visszanézhető, hová figyeltek a fejek annál a lépésnél. A szín a súly négyzetgyöke
    (hogy a kis súlyok is látsszanak), egyetlen árnyalat, világos és sötét módban külön hangolva.
    Sebesség: ~65 → ~52 token/s (a tárolás és a rajzolás ára).
  - **Fejek szerepe, mérve** (`npm --prefix web run heads`: steps10k, a validációs szöveg első 6000 karaktere,
    teacher forcing; az érték az adott pozíció(k)ra jutó átlagos súly):

    | szerep | legerősebb fejek | 36 fej átlaga | várakozásom |
    |---|---|---|---|
    | előző karakter | 1. réteg 6. fej **0,97**, 1. réteg 3. fej **0,96**, 2. réteg 1. fej 0,72 | 0,16 | talált |
    | előző versszám (sortörés után, a következő versszám előtt; 44 eset) | 3. réteg 3. fej **0,81**, 3. réteg 5. fej **0,80**, 2. réteg 3. fej **0,79** | 0,17 | talált |
    | a szó első betűje (a szó ≥ 3. betűjénél) | 1. réteg 2. fej 0,25 | 0,06 | **nem talált** |

    - **Az 1. réteg két feje tiszta „előző karakter” fej** (97%, 96%): ezzel jut el az információ a szomszédos
      betűkről – a bigram tudása beépítve a hálóba.
    - **A versszámot a modell tényleg „kiolvassa”:** amikor sortörés után az új vers számát kell leírnia, a 2–3.
      réteg három feje a súly ~80%-át az előző vers számjegyeire teszi (a véletlen kb. 1–2% lenne). A felületen
      ez szépen látszik: a *3* írásakor a 3. réteg 3. feje szinte csak az előző *2*-esre néz.
    - **„Szókezdet-fej” ebben a modellben nincs** (a 4b 6. lépcsőjében volt): a szó első betűjére jutó súly
      legfeljebb 0,25. A szóhatár információja máshogy, valószínűleg több fej együttesében jelenik meg.
    - **Az átlagos távolság rétegenként** 4,8 · 64,7 · 12,5 · 18,1 · 26,5 · 55,5 pozíció: az 1. réteg közelre néz,
      a 2. és a 6. réteg messzire – nem igaz, hogy „minél mélyebb, annál messzebb”.

### Futtatás

```bash
uv run scripts/00_check_env.py
uv run scripts/01_download.py
uv run scripts/02_prepare.py          # --format A|B|C, --seed, --val-fraction
uv run scripts/03_tokenize.py
uv run scripts/04_baselines.py
uv run scripts/05_bigram.py           # --device auto|cpu|mps, --steps, --lr, --batch-size, --block-size
uv run scripts/06_attention_math.py
uv run scripts/07_transformer.py --stage 6 --plot-attention   # --stage 0..6, --device, --steps, --n-embd, --block-size
uv run scripts/08_train.py --check-attention
uv run scripts/08_train.py --overfit-batch --max-steps 300 --batch-size 16
uv run scripts/08_train.py --name gpt10m                     # ~15 perc; --resume a folytatáshoz
uv run scripts/09_plot_loss.py --name gpt10m                 # → outputs/loss_gpt10m.png
uv run scripts/10_generate.py --prompt 'És monda Isten:'      # --temperature, --top-k, --top-p, --num-samples
uv run scripts/10_generate.py --compare                       # T = 0 / 0,5 / 0,8 / 1,0 / 1,3 egymás alatt
uv run scripts/10_generate.py --explain 15                    # lépésenkénti magyarázat
uv run scripts/11_sampling_analysis.py --name gpt10m          # kalibráció, bemagolás, szerkezet, sebesség (~2 perc)
uv run scripts/12_experiments.py --list                       # a 7. fázis kísérletei és állapotuk
uv run scripts/12_experiments.py --groups 1,2,3               # futtatás egymás után (háttérben is futtatható)
uv run scripts/13_compare.py --groups 0,1,2,3                 # táblázat, zajszint, pozíció szerinti loss
uv run scripts/13_compare.py --groups 0,6,7,8,9 --refresh     # a régi futások újramérése az új mércékkel
uv run scripts/02_prepare.py --format C --out-dir data/formatC   # + 03_tokenize.py --data-dir … --vocab-from data/prepared/vocab.json
uv run scripts/08_train.py --name x --activation gelu --dtype bfloat16   # --tie-weights, --data-dir, --block-size
uv run scripts/10_generate.py --name gpt10m --plain           # folyó szöveg, versszámok és fejlécek nélkül
uv run scripts/14_tokenizers.py | tee outputs/tokenizers.log   # 8a: ábécé, szótag, BPE; → data/tok_<név>/
uv run scripts/15_export_web.py --name steps10k               # 9a: export a böngészős változathoz → web/public/models/
cd web && npm test                                           # 9a: a TS-modell és -tokenizáló összevetése a PyTorch-csal
npm --prefix web run dev                                     # 9b: böngészős felület → http://localhost:5173
npm --prefix web run heads                                   # 9c: a figyelőfejek szerepének mérése
```
