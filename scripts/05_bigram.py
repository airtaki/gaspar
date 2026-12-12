"""3. fázis / b) Bigram nyelvmodell neurális hálóként, gradiens-ereszkedéssel tanítva.

Ugyanaz a V×V-es táblázat, mint a 04_baselines.py bigramjában, de most nem számoljuk,
hanem tanítjuk: véletlen kezdőértékekből indul, és a gradiens-ereszkedés addig igazítja,
amíg a loss csökken. A várt eredmény: a tanított modell ugyanoda jut, ahová a számolás.

A modell egyetlen nn.Embedding(V, V) réteg. Az i. sora az i. karakter után következő
karakterek nyers pontszámai (logitok). Softmax-szal ezekből valószínűségek lesznek:
  P(b | a) = exp(logit[a, b]) / Σ_c exp(logit[a, c])

A tanítási ciklus lépései (minden modellnél ugyanezek lesznek):
  1. adag:            x, y = get_batch(...)
  2. előreszámolás:   logits, loss = model(x, y)
  3. gradiensek:      loss.backward()    – minden paraméterre: merre csökken a loss?
  4. lépés:           optimizer.step()   – a paraméterek elmozdítása arra
  5. nullázás:        optimizer.zero_grad()  – különben a gradiensek összeadódnának

Futtatás:
  uv run scripts/05_bigram.py                 # automatikus eszközválasztás (Macen: mps)
  uv run scripts/05_bigram.py --device cpu    # összevetéshez
"""

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaspar.data import get_batch, load_tokenizer, load_tokens, pick_device

SEED = 1908


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # Az nn.Embedding egy kereső tábla: az i. token helyére a tábla i. sorát teszi.
        # Kezdetben véletlen számok (standard normális eloszlásból).
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        # idx: (B, T) egész számok  →  logits: (B, T, V)
        # B = batch (hány részlet), T = time (a részlet hossza), V = vocab (szótárméret)
        logits = self.token_embedding_table(idx)

        if targets is None:
            return logits, None
        # A cross_entropy (N, V) alakú logitokat és N hosszú célt vár,
        # ezért a B és T dimenziót összevonjuk: B·T darab független előrejelzés.
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, generator=None) -> torch.Tensor:
        """Generálás: a modell kimenetéből húzunk egy tokent, hozzáfűzzük, és kezdjük elölről."""
        for _ in range(max_new_tokens):
            # A bigramnak elég lenne az utolsó token, de a teljes sorozatot adjuk át:
            # a transformer ugyanezt a felületet kapja majd, és ott már az egész számít.
            logits, _ = self(idx)
            logits = logits[:, -1, :]  # csak az utolsó pozíció előrejelzése kell: (B, V)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(idx.device)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


@torch.no_grad()
def estimate_loss(model, data: dict, args, device: str) -> dict:
    """Sok adagon átlagolt loss mindkét halmazra.

    Egyetlen adag loss-a zajos (véletlenül könnyű vagy nehéz részletek), ezért átlagolunk.
    A @torch.no_grad() miatt nem épül számítási gráf: gyorsabb, és kevesebb memóriát használ.
    """
    model.eval()  # kiértékelő mód (most még nincs hatása; dropoutnál lesz jelentősége)
    out = {}
    for split, tokens in data.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(tokens, args.batch_size, args.block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # vissza tanító módba
    return out


def counted_bigram_val_loss(train: torch.Tensor, val: torch.Tensor, V: int) -> tuple[float, torch.Tensor]:
    """Összehasonlításul: a számolt bigram validációs loss-a (ugyanaz, mint a 04_baselines.py-ban)."""
    counts = torch.bincount(train[:-1] * V + train[1:], minlength=V * V).view(V, V).float() + 1.0
    probs = counts / counts.sum(dim=1, keepdim=True)
    return -torch.log(probs[val[:-1], val[1:]]).mean().item(), probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps vagy cuda")
    parser.add_argument("--batch-size", type=int, default=32, help="hány részlet egy adagban")
    parser.add_argument("--block-size", type=int, default=8, help="egy részlet hossza (kontextus)")
    parser.add_argument("--steps", type=int, default=5000, help="tanítási lépések száma")
    parser.add_argument("--lr", type=float, default=1e-2, help="tanulási ráta")
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=200)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = pick_device(args.device)
    tok = load_tokenizer()
    data = {"train": load_tokens("train"), "val": load_tokens("val")}
    V = tok.vocab_size

    model = BigramLanguageModel(V).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Eszköz: {device}   paraméterek: {n_params:,}   ({V}×{V})")
    print(f"batch={args.batch_size}  block={args.block_size}  lépések={args.steps}  lr={args.lr}\n")

    # Józansági ellenőrzés: a tanítás előtti loss.
    # Ha a modell minden karakterre egyforma valószínűséget adna, ln V lenne.
    # A véletlen kezdőértékek miatt az eloszlás nem egyenletes, ezért kicsit magasabb lesz.
    print(f"Elvárt kezdő loss (egyenletes eloszlásnál): ln {V} = {math.log(V):.4f}")

    # AdamW: a sima gradiens-ereszkedés okosabb változata. Paraméterenként követi a gradiensek
    # átlagát és nagyságát, és ehhez igazítja a lépésközt. Ma szinte minden nyelvi modell ezzel tanul.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start = time.perf_counter()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, data, args, device)
            print(f"  lépés {step:>5}:  train {losses['train']:.4f}   val {losses['val']:.4f}")
        if step == args.steps:
            break

        x, y = get_batch(data["train"], args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - start
    print(f"\nIdő: {elapsed:.1f} s  ({elapsed / args.steps * 1000:.2f} ms/lépés, a kiértékelésekkel együtt)")

    # Összevetés a számolt bigrammal
    counted_loss, counted_probs = counted_bigram_val_loss(data["train"], data["val"], V)
    learned_probs = F.softmax(model.token_embedding_table.weight.detach().cpu(), dim=-1)
    print(f"\nSzámolt bigram val loss:  {counted_loss:.4f}")
    print(f"Tanított bigram val loss: {losses['val']:.4f}")

    print("\nA két táblázat néhány sora (a 3 legvalószínűbb folytatás):")
    for ch in ["c", "g", "É"]:
        i = tok.stoi[ch]
        for name, probs in [("számolt", counted_probs), ("tanított", learned_probs)]:
            p, ix = probs[i].topk(3)
            options = ", ".join(f"{tok.itos[j.item()]!r} {pj:.0%}" for pj, j in zip(p, ix))
            print(f"  {ch!r} után, {name:<8}: {options}")

    print("\nGenerált szöveg (500 karakter):\n" + "-" * 60)
    gen = torch.Generator().manual_seed(SEED)
    context = torch.tensor([[tok.stoi["\n"]]], device=device)
    print(tok.decode(model.generate(context, 500, generator=gen)[0].tolist()))
    print("-" * 60)


if __name__ == "__main__":
    main()
