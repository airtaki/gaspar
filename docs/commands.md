# Parancsok

Minden parancs a projekt gyökeréből fut. A `uv run` első alkalommal magától
létrehozza a környezetet (Python 3.14, PyTorch). A szkriptek eredménye a
`data/`, a `checkpoints/` és az `outputs/` mappába kerül; ezek nincsenek a
gitben, a szkriptekkel bármikor újra előállíthatók. Hogy melyik parancs mit
mért és miért, az a [fázisok](phases/README.md) leírásában van.

## Környezet és adat (0–2. fázis)

```bash
uv run scripts/00_check_env.py
uv run scripts/01_download.py
uv run scripts/02_prepare.py          # --format A|B|C, --seed, --val-fraction
uv run scripts/03_tokenize.py
uv run scripts/02_prepare.py --format C --out-dir data/formatC   # + 03_tokenize.py --data-dir … --vocab-from data/prepared/vocab.json
```

## Alapvonalak, bigram, figyelem (3–4. fázis)

```bash
uv run scripts/04_baselines.py
uv run scripts/05_bigram.py           # --device auto|cpu|mps, --steps, --lr, --batch-size, --block-size
uv run scripts/06_attention_math.py
uv run scripts/07_transformer.py --stage 6 --plot-attention   # --stage 0..6, --device, --steps, --n-embd, --block-size
```

## Tanítás (5. fázis)

```bash
uv run scripts/08_train.py --check-attention
uv run scripts/08_train.py --overfit-batch --max-steps 300 --batch-size 16
uv run scripts/08_train.py --name gpt10m                     # ~15 perc; --resume a folytatáshoz
uv run scripts/09_plot_loss.py --name gpt10m                 # → outputs/loss_gpt10m.png
uv run scripts/08_train.py --name x --activation gelu --dtype bfloat16   # --tie-weights, --data-dir, --block-size
```

## Generálás (6. fázis)

```bash
uv run scripts/10_generate.py --prompt 'És monda Isten:'      # --temperature, --top-k, --top-p, --num-samples
uv run scripts/10_generate.py --compare                       # T = 0 / 0,5 / 0,8 / 1,0 / 1,3 egymás alatt
uv run scripts/10_generate.py --explain 15                    # lépésenkénti magyarázat
uv run scripts/10_generate.py --name gpt10m --plain           # folyó szöveg, versszámok és fejlécek nélkül
uv run scripts/11_sampling_analysis.py --name gpt10m          # kalibráció, bemagolás, szerkezet, sebesség (~2 perc)
```

## Kísérletek (7. fázis)

```bash
uv run scripts/12_experiments.py --list                       # a 7. fázis kísérletei és állapotuk
uv run scripts/12_experiments.py --groups 1,2,3               # futtatás egymás után (háttérben is futtatható)
uv run scripts/13_compare.py --groups 0,1,2,3                 # táblázat, zajszint, pozíció szerinti loss
uv run scripts/13_compare.py --groups 0,6,7,8,9 --refresh     # a régi futások újramérése az új mércékkel
```

## Tokenizálók (8. fázis)

```bash
uv run scripts/14_tokenizers.py | tee outputs/tokenizers.log   # 8a: ábécé, szótag, BPE; → data/tok_<név>/
```

## Böngészős változat (9. fázis)

A `web/` mappa Node.js 24+-t kér; a csomagokat egyszer kell telepíteni:
`npm --prefix web ci`.

```bash
uv run scripts/15_export_web.py --name steps10k               # 9a: export a böngészős változathoz → web/public/models/
cd web && npm test                                           # 9a: a TS-modell és -tokenizáló összevetése a PyTorch-csal
npm --prefix web run dev                                     # 9b: böngészős felület → http://localhost:5173
npm --prefix web run heads                                   # 9c: a figyelőfejek szerepének mérése
npm --prefix web run typecheck                               # típusellenőrzés
```
