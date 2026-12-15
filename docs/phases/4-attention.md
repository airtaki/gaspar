# 4. fázis – Self-attention és transformer

**Feladat:** self-attention lépésről lépésre → transformer blokk. **Szkriptek:** `06_attention_math.py`, `07_transformer.py`.

## 4a – a figyelem matematikája

(`06_attention_math.py`, tanítás nélkül):
- A múlt átlaga ciklussal, alsó háromszögmátrixszal és maszkolt softmax-szal: mindhárom azonos.
  A softmaxos alakban a súlyok tetszőleges pontszámokból jöhetnek → ezt tanulja a self-attention.
- Egy fej: query („mit keresek?”), key („mit kínálok?”), value („ezt adom át”); pontszám = q·k,
  ok-okozati maszk (nincs jövőbe nézés), soronként 1-re összegződő súlyok.
- Skálázás: var(q·k) ≈ d (4 → 4,0; 256 → 255), 1/√d-vel ≈ 1. Skálázás nélkül d = 256-nál a softmax
  legnagyobb súlya átlagosan 0,93 (majdnem egy-forró), skálázva 0,36.
- Pozíció: beágyazás nélkül az „És monda Isten” és a betűinek keveréke az utolsó pozíción
  azonos kimenetet ad → a figyelem a sorrendre vak, ezért kell a pozíció-beágyazás.

## 4b – transformer lépcsőnként

(`07_transformer.py --stage 0..6`): C = 128, kontextus 128, 4 fej, 4 blokk,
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

---

← [3. fázis – Bigram alapmodell](3-bigram.md) · [Fázisok](README.md) · [5. fázis – Tanítás élesben](5-training.md) →
