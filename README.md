# Gaspar

Karakterszintű GPT-nyelvmodell a nulláról, a revideált Károli-Biblia (1908)
szövegén tanítva, Andrej Karpathy nanoGPT-je és „Let's build GPT” videója
nyomán. Tanulóprojekt, nem termék: a cél az volt, hogy minden lépésnél értsük,
mi történik és miért, és hogy minden ötletnek lemérjük az árát és a hasznát. A
végén a modell a böngészőben is fut, saját, könyvtár nélküli TypeScript-
számítással és élő figyelemtérképpel.

> **Mert úgy szerette Isten** a királyt, a mint az egész Izráelen Kármelből kell
> semmit sem rendelte. 26 Nemcsak a tanácsosok közt felmennek, hanem mindenek, a
> kik eljőnek vala a király…

Stílust tanult, nem jelentést: a régies igealakok, a bibliai mondatritmus, a
nevek és a versszámok a helyükön vannak, a tartalom kitalált.

## Gyors kezdés

Kell hozzá [uv](https://docs.astral.sh/uv/) (a Python 3.14-et és a PyTorch-ot
magától hozza), és a böngészős részhez [Node.js](https://nodejs.org) 24 vagy
újabb. A tanítás GPU-n az igazi (Apple MPS vagy CUDA); CPU-n is fut, csak
sokkal lassabban.

```bash
git clone https://github.com/airtaki/gaspar.git
cd gaspar
uv run scripts/00_check_env.py      # Python, PyTorch, GPU
uv run scripts/01_download.py       # a Károli-Biblia CSV-je → data/raw/
uv run scripts/02_prepare.py        # tanító- és validációs szöveg
uv run scripts/03_tokenize.py       # karakterszintű tokenek
uv run scripts/08_train.py --name gpt10m
uv run scripts/10_generate.py --prompt 'És monda Isten:' --temperature 0.8
```

A tanítás egy Apple M5 Max-on kb. 12 perc (10,8 M paraméter, 5000 lépés); a
`--dtype bfloat16` kapcsolóval a Mac GPU-ján 1,6-szor gyorsabb, azonos
eredménnyel.

**A böngészőben:** exportáld a modellt, és indítsd el a felületet:

```bash
uv run scripts/15_export_web.py --name gpt10m
npm --prefix web ci
npm --prefix web run dev            # → http://localhost:5173
```

Csúszkák a mintavételhez, a „Mit lát a modell?” panel a jelöltekkel, és az élő
figyelemtérkép: melyik fej hová figyelt az egyes lépéseknél.

## Számokban

|                  |                                                                                      |
| ---------------- | ------------------------------------------------------------------------------------ |
| Tanítószöveg     | 3,52 M karakter (1070 fejezet), validáció 0,41 M (119 véletlen fejezet)              |
| Szótár           | 90 karakter                                                                          |
| Legjobb modell   | `steps10k`: 6 réteg × 6 fej × 384, 10,8 M paraméter, 10 000 lépés                    |
| Legjobb eredmény | val **0,999 nat = 1,44 bit/karakter**; csúszóablakosan **0,950 = 1,37 bit/karakter** |
| Tanítások        | 30 futás, összesen kb. 6,2 óra GPU-idő (Apple M5 Max, MPS)                           |

Az út az egyenletes találgatástól (4,50) a legjobb modellig (0,999), a
tanulságok és a „várakozás és valóság” mérlege az
[összefoglalóban](docs/summary.md) van.

## Dokumentáció

- [Összefoglaló](docs/summary.md): a történet, a loss-létra, a tanulságok, a
  nyitott kérdések
- [Fázisok](docs/phases/README.md): a munkanapló, fázisonként a döntések, a
  mérések, a várakozások és az eredmények
- [Parancsok](docs/commands.md): minden szkript és kapcsoló, fázisok szerint

## A projekt felépítése

```
gaspar/        a szkriptek közös kódja: tokenizálók, adat, modell, kiértékelés, kísérletek
scripts/       fázisonként egy-egy számozott, önállóan futtatható szkript
web/           a böngészős változat: a modell TypeScriptben, felület, tesztek
docs/          összefoglaló, fázisnapló, parancsok
data/          letöltött és előállított adat (nincs a gitben)
checkpoints/   a tanított modellek (nincs a gitben)
outputs/       ábrák, naplók, mérések (nincs a gitben)
```

| Szkript                   | Fázis                              | Mit csinál                                            |
| ------------------------- | ---------------------------------- | ----------------------------------------------------- |
| `00_check_env.py`         | [0](docs/phases/0-environment.md)  | ellenőrzi a környezetet, összeméri a CPU-t és a GPU-t |
| `01_download.py`          | [1](docs/phases/1-data.md)         | letölti a Károli-Biblia CSV-jét, lenyomattal          |
| `02_prepare.py`           | [1](docs/phases/1-data.md)         | tanítószöveg és tanító/validációs felosztás           |
| `03_tokenize.py`          | [2](docs/phases/2-tokenization.md) | karakterszintű tokenizálás                            |
| `04_baselines.py`         | [3](docs/phases/3-bigram.md)       | számolt alapvonalak: egyenletes, unigram, bigram      |
| `05_bigram.py`            | [3](docs/phases/3-bigram.md)       | bigram modell neurális hálóként                       |
| `06_attention_math.py`    | [4](docs/phases/4-attention.md)    | a self-attention matematikája, tanítás nélkül         |
| `07_transformer.py`       | [4](docs/phases/4-attention.md)    | a transformer lépcsőnként                             |
| `08_train.py`             | [5](docs/phases/5-training.md)     | éles tanítás                                          |
| `09_plot_loss.py`         | [5](docs/phases/5-training.md)     | a tanítási görbék kirajzolása                         |
| `10_generate.py`          | [6](docs/phases/6-generation.md)   | szöveg generálása                                     |
| `11_sampling_analysis.py` | [6](docs/phases/6-generation.md)   | mérések a generálásról                                |
| `12_experiments.py`       | [7](docs/phases/7-experiments.md)  | a kísérletek futtatása egymás után                    |
| `13_compare.py`           | [7](docs/phases/7-experiments.md)  | a kísérletek összesítése és összevetése               |
| `14_tokenizers.py`        | [8](docs/phases/8-tokenizers.md)   | ábécé-, szótag- és BPE-tokenizálók                    |
| `15_export_web.py`        | [9](docs/phases/9-browser.md)      | export a böngészős változathoz                        |

A tanítószöveg forrása a
[scrollmapper/bible_databases](https://github.com/scrollmapper/bible_databases)
`HunKar.csv` fájlja; a repó nem tartalmazza, a `01_download.py` tölti le.

## Licenc

[MIT](LICENSE) © airtaki. Szabadon használható, módosítható és továbbadható; a
szerzői jogi megjegyzésnek és a licenc szövegének minden példánnyal együtt kell
maradnia.
