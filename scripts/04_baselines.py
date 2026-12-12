"""3. fázis / a) Számolt alapvonalak – tanítás és gradiens nélkül.

Három egyre okosabb „modell”, mindegyik csak számolással:
  1. Egyenletes: minden karakter egyformán valószínű.
  2. Unigram:    a karakterek gyakorisága (az 'a' gyakori, az 'Ű' ritka), az előzményt nem nézi.
  3. Bigram:     melyik karakter után melyik jön – egy V×V-es gyakorisági táblázat.

Mit mérünk? A validációs loss-t: az átlagos negatív log-valószínűséget, amit a modell
a validációs szöveg következő karakterére ad.
  loss = -átlag( ln P(következő karakter | előzmény) )
Minél kisebb, annál kevésbé „lepődik meg” a modell a szövegen. Ez ugyanaz a cross-entropy,
amit a neurális hálók tanításakor minimalizálunk, tehát ezekhez az értékekhez mérhetünk
minden későbbi modellt.

Mértékegység: a természetes alapú logaritmus miatt nat/karakter. Osztva ln 2-vel bit/karakter:
ennyi bit kellene átlagosan egy karakter tömörítéséhez, ha a modell valószínűségeit használnánk.

Futtatás:
  uv run scripts/04_baselines.py
"""

import math

import torch

from gaspar.data import load_tokenizer, load_tokens

SEED = 1908
SMOOTHING = 1.0  # minden számlálóhoz hozzáadott érték (Laplace-simítás)


def nll(probs_of_actual: torch.Tensor) -> float:
    """Átlagos negatív log-valószínűség (nat)."""
    return -torch.log(probs_of_actual).mean().item()


def report(name: str, train_loss: float, val_loss: float) -> None:
    print(f"  {name:<11} train {train_loss:.4f}   val {val_loss:.4f} nat   ({val_loss / math.log(2):.3f} bit/karakter)")


def sample(next_probs, tok, length: int, gen: torch.Generator) -> str:
    """Szöveg generálása: mindig a következő karakter eloszlásából húzunk egyet."""
    idx = tok.stoi["\n"]
    out = []
    for _ in range(length):
        idx = torch.multinomial(next_probs(idx), 1, generator=gen).item()
        out.append(idx)
    return tok.decode(out)


def main() -> None:
    tok = load_tokenizer()
    train, val = load_tokens("train"), load_tokens("val")
    V = tok.vocab_size
    gen = torch.Generator().manual_seed(SEED)

    print(f"Szótár: {V} token, train: {len(train):,}, val: {len(val):,} token\n")
    print("Loss (alacsonyabb = jobb):")

    # 1. Egyenletes eloszlás: P = 1/V mindenre, a loss tehát pontosan ln V.
    uniform = torch.full((V,), 1.0 / V)
    report("egyenletes", math.log(V), math.log(V))

    # 2. Unigram: gyakoriságok a tanítószövegből, simítással.
    #    A simítás nélkül egy, a tanítóban elő nem forduló karakter valószínűsége 0 lenne,
    #    a ln 0 pedig mínusz végtelen → a loss végtelen.
    uni_counts = torch.bincount(train, minlength=V).float() + SMOOTHING
    unigram = uni_counts / uni_counts.sum()
    report("unigram", nll(unigram[train]), nll(unigram[val]))

    # 3. Bigram: V×V-es táblázat, counts[a, b] = hányszor követte az a karaktert a b.
    #    Trükk: az (a, b) párt egyetlen számmá alakítjuk (a*V + b), és azt számoljuk meg.
    pairs = train[:-1] * V + train[1:]
    bi_counts = torch.bincount(pairs, minlength=V * V).view(V, V).float() + SMOOTHING
    bigram = bi_counts / bi_counts.sum(dim=1, keepdim=True)  # soronként normálva: P(b | a)
    report("bigram", nll(bigram[train[:-1], train[1:]]), nll(bigram[val[:-1], val[1:]]))

    zero_pairs = (bi_counts == SMOOTHING).sum().item()
    print(f"\nA {V}×{V} = {V * V} lehetséges karakterpárból {zero_pairs} soha nem fordul elő a tanítószövegben.")

    # Mit tanult a bigram? Néhány karakter után a legvalószínűbb folytatások.
    print("\nA bigram szerint a legvalószínűbb következő karakterek:")
    for ch in ["\n", "c", "g", "z", "1", "É"]:
        p, ix = bigram[tok.stoi[ch]].topk(5)
        options = ", ".join(f"{tok.itos[i.item()]!r} {pi:.0%}" for pi, i in zip(p, ix))
        print(f"  {ch!r:>5} után: {options}")

    print("\nGenerált szöveg (300 karakter, '\\n'-ből indulva):")
    for name, fn in [
        ("egyenletes", lambda _: uniform),
        ("unigram", lambda _: unigram),
        ("bigram", lambda i: bigram[i]),
    ]:
        print(f"\n--- {name} " + "-" * (50 - len(name)))
        print(sample(fn, tok, 300, gen))


if __name__ == "__main__":
    main()
