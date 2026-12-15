# 5. fázis – Tanítás élesben

**Feladat:** AdamW, kiértékelés, checkpoint, dropout. **Szkriptek:** `08_train.py`, `09_plot_loss.py`.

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

---

← [4. fázis – Self-attention és transformer](4-attention.md) · [Fázisok](README.md) · [6. fázis – Generálás](6-generation.md) →
