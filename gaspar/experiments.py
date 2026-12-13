"""A 7. fázis kísérletei: mindegyik a gpt10m alapmodellhez képest egyetlen dologban tér el.

Egy kísérlet: (csoport, futás neve, a 08_train.py kapcsolói az alapbeállításokhoz képest, rövid leírás).

DATASETS: a különleges adatváltozatok (mappa → a 02_prepare.py kapcsolói). Ha egy kísérlet --data-dir-rel
ilyen mappát kér, és az még nincs kész, a futtató előbb elkészíti (02_prepare + 03_tokenize, közös szótárral).
"""

BASELINE = "gpt10m"

EXPERIMENTS = [
    (0, BASELINE, [], "alapmodell (6×384, kontextus 256, dropout 0,2, 5000 lépés)"),
    # 1. Zajszint: ugyanaz a beállítás, más véletlen kezdőértékek és adagsorrend.
    (1, "seed1", ["--seed", "1"], "seed 1"),
    (1, "seed2", ["--seed", "2"], "seed 2"),
    # 2. Hosszabb tanítás (a koszinuszos lr-csökkentés is 10 000 lépésre nyúlik).
    (2, "steps10k", ["--max-steps", "10000"], "10 000 lépés"),
    # 3. Dropout.
    (3, "dropout0", ["--dropout", "0"], "dropout 0"),
    (3, "dropout01", ["--dropout", "0.1"], "dropout 0,1"),
    (3, "dropout03", ["--dropout", "0.3"], "dropout 0,3"),
    # 4. Modellméret: ugyanannyi adat, kevesebb vagy több paraméter.
    (4, "small3m", ["--n-layer", "4", "--n-head", "4", "--n-embd", "256"], "kicsi: 4 réteg × 4 fej × 256"),
    (4, "deep21m", ["--n-layer", "12"], "mély: 12 réteg × 6 fej × 384"),
    (4, "wide25m", ["--n-layer", "8", "--n-head", "8", "--n-embd", "512"], "széles: 8 réteg × 8 fej × 512"),
    # 5. Adatmennyiség: a tanítófejezetek véletlen 10 / 30 / 60%-a, a validáció változatlan.
    (5, "frac10", ["--data-dir", "data/frac10"], "a tanítószöveg 10%-a"),
    (5, "frac30", ["--data-dir", "data/frac30"], "a tanítószöveg 30%-a (≈ tiny Shakespeare)"),
    (5, "frac60", ["--data-dir", "data/frac60"], "a tanítószöveg 60%-a"),
]

DATASETS = {
    "data/frac10": ["--train-fraction", "0.1"],
    "data/frac30": ["--train-fraction", "0.3"],
    "data/frac60": ["--train-fraction", "0.6"],
}


def describe(name: str) -> tuple[int, str]:
    for group, n, _, label in EXPERIMENTS:
        if n == name:
            return group, label
    return -1, ""
