"""A 7. fázis kísérletei: mindegyik a gpt10m alapmodellhez képest egyetlen dologban tér el.

Egy kísérlet: (csoport, futás neve, a 08_train.py kapcsolói az alapbeállításokhoz képest, rövid leírás).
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
]


def describe(name: str) -> tuple[int, str]:
    for group, n, _, label in EXPERIMENTS:
        if n == name:
            return group, label
    return -1, ""
