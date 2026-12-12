"""4. fázis / a) A self-attention matematikája – tanítás nélkül, kis tenzorokon.

Négy rész:
  1. A „múlt átlaga” háromféleképpen: ciklussal, mátrixszorzással, softmax-szal.
  2. Egyetlen figyelőfej: query, key, value – egy valódi Károli-részleten.
  3. Miért kell az 1/√d skálázás?
  4. Miért kell pozíció-beágyazás?

A súlyok itt véletlenek (nincs tanítás), ezért a figyelési minták még értelmetlenek.
A cél a mechanika megértése; a megtanult mintákat a 4b-ben rajzoljuk ki.

Futtatás:
  uv run scripts/06_attention_math.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaspar.data import load_tokenizer

torch.manual_seed(1908)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=120)


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def print_matrix(m: torch.Tensor, labels: list[str]) -> None:
    """Négyzetes súlymátrix kiírása: sor = aki figyel, oszlop = akire figyel."""
    print("        " + "".join(f"{lab!r:>6}" for lab in labels))
    for lab, row in zip(labels, m):
        print(f"  {lab!r:>5} " + "".join(f"{v:6.2f}" if v > 0 else "     ·" for v in row.tolist()))


# ---------------------------------------------------------------------------
def part1_average_of_past() -> None:
    title("1. A múlt átlaga – háromféleképpen")
    print("""A cél: minden t pozícióra az x[0..t] vektorok átlaga (önmagát is beleértve, a jövőt nem).
Ez a legegyszerűbb „kommunikáció” a pozíciók között: mindenki egyformán figyel a múltra.""")

    T, C = 5, 2  # 5 pozíció, mindegyiken egy 2 dimenziós vektor
    x = torch.randn(T, C)
    print(f"\nx ({T}×{C}):\n{x}")

    # a) Ciklussal: érthető, de lassú (Pythonban fut, nem párhuzamosítható).
    avg1 = torch.zeros(T, C)
    for t in range(T):
        avg1[t] = x[: t + 1].mean(dim=0)

    # b) Mátrixszorzással: alsó háromszögmátrix, soronként 1-re normálva.
    #    A wei[t, s] súly azt mondja meg, mennyit vesz át a t pozíció az s pozícióból.
    #    A háromszög alak miatt s > t (a jövő) súlya 0.
    wei = torch.tril(torch.ones(T, T))
    wei = wei / wei.sum(dim=1, keepdim=True)
    avg2 = wei @ x  # (T, T) @ (T, C) → (T, C)

    # c) Softmax-szal: a jövőt -∞-re állítjuk, a softmax ebből 0-t csinál, a többit normálja.
    #    Itt a pontszámok még mind 0-k → egyenlő súlyok. De bármilyen pontszám lehetne!
    scores = torch.zeros(T, T)
    tril = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(tril == 0, float("-inf"))
    wei3 = F.softmax(scores, dim=-1)
    avg3 = wei3 @ x

    print(f"\nA súlymátrix (b és c esetén ugyanaz):\n{wei3}")
    print(f"\nAz eredmény:\n{avg3}")
    print(f"\nciklus == mátrixszorzás: {torch.allclose(avg1, avg2)}")
    print(f"ciklus == softmax:       {torch.allclose(avg1, avg3)}")
    print("""
A c) változat a kulcs: a súlyok itt csupa 0 pontszámból jöttek, ezért egyenlők.
Ha a pontszámokat az adatból számoljuk, minden pozíció maga döntheti el, kire mennyire figyel.
Ez a self-attention.""")


# ---------------------------------------------------------------------------
def part2_single_head(tok) -> None:
    title("2. Egyetlen figyelőfej: query, key, value")
    text = "És monda"
    idx = torch.tensor(tok.encode(text))
    T, C, head_size = len(idx), 32, 16
    print(f"Szöveg: {text!r}  →  {T} token, beágyazás: C={C}, fejméret: {head_size}")

    # Karakter-beágyazás: minden tokenhez egy C dimenziós (itt még véletlen) vektor.
    embedding = nn.Embedding(tok.vocab_size, C)
    x = embedding(idx)  # (T, C)

    # Három lineáris vetítés ugyanabból a vektorból:
    #   query: „mit keresek?”   key: „mit kínálok?”   value: „ha engem választasz, ezt adom át”
    query = nn.Linear(C, head_size, bias=False)
    key = nn.Linear(C, head_size, bias=False)
    value = nn.Linear(C, head_size, bias=False)
    q, k, v = query(x), key(x), value(x)  # mindhárom (T, head_size)

    # Pontszám: a t pozíció query-je skalárisan szorozva az s pozíció key-ével.
    # Nagy pontszám = „illik a kérdésemre”. A skálázásról a 3. rész szól.
    scores = q @ k.T * head_size**-0.5  # (T, head_size) @ (head_size, T) → (T, T)

    # Ok-okozati (causal) maszk: a jövőbe nem lehet nézni, különben a modell
    # egyszerűen „kiolvasná” a megjósolandó következő karaktert.
    tril = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(scores, dim=-1)

    out = wei @ v  # (T, T) @ (T, head_size) → (T, head_size)

    print("\nFigyelmi súlyok (sor: ki figyel, oszlop: kire; · = jövő, tiltott):")
    print_matrix(wei.detach(), list(text))
    print(f"\nSoronkénti összeg: {wei.sum(dim=1).detach()}")
    print(f"A kimenet alakja: {tuple(out.shape)} – minden pozíción egy {head_size} dimenziós vektor,")
    print("a múltbeli value-k súlyozott keveréke. A súlyok most véletlenek; tanítás után lesz értelmük.")


# ---------------------------------------------------------------------------
def part3_scaling() -> None:
    title("3. Miért kell az 1/√d skálázás?")
    print("""Ha q és k elemei egységnyi szórásúak, a q·k skaláris szorzat d tag összege,
így a szórásnégyzete kb. d. Nagy fejméretnél a pontszámok nagyon szétszóródnak.""")

    T = 8
    print(f"\n{'fejméret':>9} {'var(q·k)':>10} {'var(q·k/√d)':>13} {'max súly skálázatlan':>22} {'skálázva':>10}")
    for d in [4, 16, 64, 256]:
        q, k = torch.randn(1000, T, d), torch.randn(1000, T, d)
        raw = q @ k.transpose(-2, -1)  # (1000, T, T)
        scaled = raw * d**-0.5
        # Mennyire „hegyes” a softmax? Az utolsó sor (mindenkit lát) legnagyobb súlya, átlagolva.
        max_raw = F.softmax(raw[:, -1, :], dim=-1).max(dim=-1).values.mean()
        max_scaled = F.softmax(scaled[:, -1, :], dim=-1).max(dim=-1).values.mean()
        print(f"{d:>9} {raw.var():>10.1f} {scaled.var():>13.2f} {max_raw:>22.2f} {max_scaled:>10.2f}")

    print(f"""
Egyenletes figyelésnél {T} pozícióra a legnagyobb súly 1/{T} = {1 / T:.2f} lenne.
Skálázás nélkül a softmax nagy fejméretnél majdnem egy-forró (one-hot): minden figyelem
egyetlen pozícióra jut, és a gradiens alig tud változtatni rajta. Skálázva a szórás ~1 marad,
a kezdeti figyelem szétterül, és a tanítás dönti el, hová koncentrálódjon.""")


# ---------------------------------------------------------------------------
def part4_positions(tok) -> None:
    title("4. Miért kell pozíció-beágyazás?")
    a = "És monda Isten"
    # Ugyanazok a karakterek, az utolsó előtt összekeverve – az utolsó karakter marad.
    shuffled = list(a[:-1])
    g = torch.Generator().manual_seed(7)
    shuffled = [shuffled[i] for i in torch.randperm(len(shuffled), generator=g)]
    b = "".join(shuffled) + a[-1]
    print(f"Eredeti:     {a!r}\nÖsszekevert: {b!r}   (az utolsó karakter mindkettőben {a[-1]!r})")

    C, head_size, T = 32, 16, len(a)
    embedding = nn.Embedding(tok.vocab_size, C)
    position = nn.Embedding(T, C)  # minden pozícióhoz egy saját, tanulható vektor
    query, key, value = (nn.Linear(C, head_size, bias=False) for _ in range(3))

    def last_output(text: str, use_positions: bool) -> torch.Tensor:
        """Az utolsó pozíció kimenete egy figyelőfejből (az utolsó mindenkit lát)."""
        x = embedding(torch.tensor(tok.encode(text)))
        if use_positions:
            x = x + position(torch.arange(T))
        q, k, v = query(x), key(x), value(x)
        wei = F.softmax(q[-1] @ k.T * head_size**-0.5, dim=-1)  # csak az utolsó sor kell
        return wei @ v

    for use_pos in [False, True]:
        same = torch.allclose(last_output(a, use_pos), last_output(b, use_pos), atol=1e-6)
        label = "pozíció-beágyazással" if use_pos else "pozíció-beágyazás nélkül"
        print(f"  {label + ':':<26} az utolsó kimenet {'AZONOS' if same else 'különböző'}")

    print("""
A figyelem önmagában halmazként kezeli a múltat: a súlyozott átlag nem függ a sorrendtől.
Az utolsó pozíció számára az „És monda Isten” és a betűi keveréke megkülönböztethetetlen.
A pozíció-beágyazás minden helyhez saját vektort ad, és ezt a karakter vektorához adjuk:
így ugyanaz a karakter más helyen más vektort kap, és a sorrend információvá válik.""")


def main() -> None:
    tok = load_tokenizer()
    part1_average_of_past()
    part2_single_head(tok)
    part3_scaling()
    part4_positions(tok)


if __name__ == "__main__":
    main()
