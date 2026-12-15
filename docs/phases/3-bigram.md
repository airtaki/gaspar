# 3. fázis – Bigram alapmodell

**Feladat:** tanítási ciklus, loss. **Szkriptek:** `04_baselines.py`, `05_bigram.py`.

- **Számolt alapvonalak** (`04_baselines.py`): egyenletes, unigram, bigram +1 simítással.
  A 8100 lehetséges karakterpárból 6232 soha nem fordul elő → simítás nélkül végtelen lenne a val loss.
- **Neurális bigram** (`05_bigram.py`): `nn.Embedding(90, 90)`, 8100 paraméter, AdamW, lr 1e-2,
  batch 32, block 8, 5000 lépés. A számolt bigramhoz konvergál, a megtanult táblázat sorai szinte azonosak.
- **Kezdő loss 4,94, nem 4,50:** a standard normális kezdőértékek miatt az eloszlás már az elején sem egyenletes.
  Később (transformer) ezt kisebb kezdőértékekkel javítjuk.
- **CPU vs. GPU:** ennél a kis modellnél a CPU 2,5× gyorsabb (0,40 vs. 1,01 ms/lépés),
  mert a GPU-ra küldés költsége nagyobb, mint a nyereség. Mindkét eszközön ugyanazok a loss-értékek
  (a véletlenszám-generátor a CPU-n fut).

---

← [2. fázis – Tokenizálás](2-tokenization.md) · [Fázisok](README.md) · [4. fázis – Self-attention és transformer](4-attention.md) →
