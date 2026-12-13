"""A 7–8. fázis kísérletei: mindegyik a gpt10m alapmodellhez képest egyetlen dologban tér el
(a 11. csoport, a tokenizálók, a bf16 futáshoz képest).

Egy kísérlet: (csoport, futás neve, a 08_train.py kapcsolói az alapbeállításokhoz képest, rövid leírás).

DATASETS: a különleges adatváltozatok (mappa → a 02_prepare.py kapcsolói). Ha egy kísérlet --data-dir-rel
ilyen mappát kér, és az még nincs kész, a futtató előbb elkészíti (02_prepare + 03_tokenize, közös szótárral).
A data/tok_* mappákat (8. fázis) a 14_tokenizers.py készíti el.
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
    # 6. Kontextushossz. Az adag karakterszáma (64 × 256 = 16 384) változatlan, csak a kontextus hossza más.
    #    Összevetés a csúszóablakos lossal (minden karakter a saját kontextusa ≥ 7/8-ával).
    (6, "ctx128", ["--block-size", "128", "--batch-size", "128"], "kontextus 128 (128 × 128 karakter/adag)"),
    (6, "ctx512", ["--block-size", "512", "--batch-size", "32"], "kontextus 512 (32 × 512 karakter/adag)"),
    # 7. Architektúra-részletek.
    (7, "gelu", ["--activation", "gelu"], "GELU a ReLU helyett"),
    (7, "tied", ["--tie-weights"], "súlymegosztás (beágyazás = kimenet)"),
    # 8. Adatforma: A (csak versek) és C (folyó szöveg); összevetés csak a versek szövegén.
    (8, "formatA", ["--data-dir", "data/formatA"], "A forma: versek soronként, szám nélkül"),
    (8, "formatC", ["--data-dir", "data/formatC"], "C forma: fejezetenként folyó szöveg"),
    # 9. Számítási pontosság.
    (9, "bf16", ["--dtype", "bfloat16"], "bfloat16 vegyes pontosság"),
    # 10. csoport: a nyertesek együtt (mély + GELU + bfloat16 + 10 000 lépés); csak a dropout különbözik.
    (10, "recipe_d02", ["--n-layer", "12", "--activation", "gelu", "--dtype", "bfloat16", "--max-steps", "10000", "--dropout", "0.2"], "recept: 12 réteg, GELU, bf16, 10k lépés, dropout 0,2"),
    (10, "recipe_d01", ["--n-layer", "12", "--activation", "gelu", "--dtype", "bfloat16", "--max-steps", "10000", "--dropout", "0.1"], "recept: 12 réteg, GELU, bf16, 10k lépés, dropout 0,1"),
    # A 10k-s recept túltanult, mielőtt a tanulási ráta lehűlt volna → ugyanez 5000 lépéssel.
    (10, "recipe5k", ["--n-layer", "12", "--activation", "gelu", "--dtype", "bfloat16", "--max-steps", "5000"], "recept 5000 lépéssel: 12 réteg, GELU, bf16, dropout 0,2"),
    # 11. csoport (8. fázis): tokenizálók. Összehasonlítási alap: a bf16 futás (karakterszint, bfloat16).
    # Lépésenként azonos karakterszám (64 × 256 = 16 384): a batch a tömörítéssel arányosan kisebb,
    # így a végigolvasások száma is azonos (≈ 23). A BPE-dropoutos kódolás kevésbé tömör (≈ 2,4 kar./token).
    (11, "alpha", ["--data-dir", "data/tok_alpha", "--batch-size", "62", "--dtype", "bfloat16"], "ábécé-tokenizáló (109 token)"),
    (11, "syl1024", ["--data-dir", "data/tok_syl1024", "--batch-size", "30", "--dtype", "bfloat16"], "szótag, 1024-es szótár"),
    (11, "syl2048", ["--data-dir", "data/tok_syl2048", "--batch-size", "26", "--dtype", "bfloat16"], "szótag, 2048-as szótár"),
    (11, "bpe512", ["--data-dir", "data/tok_bpe512", "--batch-size", "29", "--dtype", "bfloat16"], "BPE 512"),
    (11, "bpe1024", ["--data-dir", "data/tok_bpe1024", "--batch-size", "24", "--dtype", "bfloat16"], "BPE 1024"),
    (11, "bpe2048", ["--data-dir", "data/tok_bpe2048", "--batch-size", "21", "--dtype", "bfloat16"], "BPE 2048"),
    (11, "bpe1024_drop", ["--data-dir", "data/tok_bpe1024", "--batch-size", "27", "--dtype", "bfloat16", "--bpe-dropout", "0.1"], "BPE 1024 + BPE-dropout 0,1"),
]

DATASETS = {
    "data/frac10": ["--train-fraction", "0.1"],
    "data/frac30": ["--train-fraction", "0.3"],
    "data/frac60": ["--train-fraction", "0.6"],
    "data/formatA": ["--format", "A"],
    "data/formatC": ["--format", "C"],
}


def describe(name: str) -> tuple[int, str]:
    for group, n, _, label in EXPERIMENTS:
        if n == name:
            return group, label
    return -1, ""
