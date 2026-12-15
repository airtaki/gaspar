# 6. fázis – Generálás

**Feladat:** temperature, top-k, top-p, kezdőszöveg; mérések. **Szkriptek:** `10_generate.py`, `11_sampling_analysis.py`.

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

---

← [5. fázis – Tanítás élesben](5-training.md) · [Fázisok](README.md) · [7. fázis – Kísérletek](7-experiments.md) →
