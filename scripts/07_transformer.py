"""4. fázis / b) A transformer lépcsőnként.

Minden lépcső egyetlen új elemet kapcsol be (lásd a STAGES táblázatot). A kikapcsolt elemek
helyén „üres” réteg (nn.Identity) áll, így a kód egyben olvasható, a lépcsők mégis külön futnak.

  0  karakter- és pozíció-beágyazás + kimeneti réteg (még nincs figyelem: lényegében bigram)
  1  + egy figyelőfej
  2  + több fej (4 fej, egyenként C/4 méretben)
  3  + feed-forward réteg (pozíciónként egy kis MLP)
  4  + N blokk egymás után (maradék és normalizálás nélkül)
  5  + reziduális kapcsolatok (és a hozzájuk tartozó vetítő rétegek)
  6  + LayerNorm (pre-norm, mint a GPT-2-ben) → teljes GPT-blokk, dropout nélkül

A tanítás egységes beállításokkal fut, hogy a lépcsők összevethetők legyenek.

Futtatás:
  uv run scripts/07_transformer.py --stage 6
  uv run scripts/07_transformer.py --stage 6 --plot-attention
  uv run scripts/07_transformer.py --stage 6 --device cpu --steps 300    # sebesség-összevetés
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaspar.data import ROOT, get_batch, load_tokenizer, load_tokens, pick_device

SEED = 1908
OUTPUT_DIR = ROOT / "outputs"

# Melyik lépcső mit kapcsol be. Minden sor pontosan egy elemmel több, mint az előző.
STAGES = {
    0: dict(n_layer=0, n_head=1, ffwd=False, residual=False, layernorm=False),
    1: dict(n_layer=1, n_head=1, ffwd=False, residual=False, layernorm=False),
    2: dict(n_layer=1, n_head=4, ffwd=False, residual=False, layernorm=False),
    3: dict(n_layer=1, n_head=4, ffwd=True, residual=False, layernorm=False),
    4: dict(n_layer=4, n_head=4, ffwd=True, residual=False, layernorm=False),
    5: dict(n_layer=4, n_head=4, ffwd=True, residual=True, layernorm=False),
    6: dict(n_layer=4, n_head=4, ffwd=True, residual=True, layernorm=True),
}

# A figyelemtérképhez használt mondat (Mózes I. 1:3, a tanítóhalmazból).
ATTENTION_TEXT = "3 És monda Isten: Legyen világosság: és lőn világosság."


class Head(nn.Module):
    """Egy figyelőfej – ugyanaz, mint a 06_attention_math.py 2. részében, csak batch-ekre."""

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # A maszk nem tanulható paraméter, de a modellel együtt kell mozognia (CPU/GPU),
        # ezért „bufferként” regisztráljuk.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.last_attention = None  # a legutóbbi súlyok, a kirajzoláshoz

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)  # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        self.last_attention = wei.detach()
        return wei @ v  # (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Több fej párhuzamosan; a kimeneteiket egymás mellé fűzzük (C/n_head · n_head = C)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, project: bool):
        super().__init__()
        self.heads = nn.ModuleList(Head(n_embd, n_embd // n_head, block_size) for _ in range(n_head))
        # Vetítés vissza a „reziduális sávba”: a maradék kapcsolattal együtt kerül be (5. lépcső).
        self.proj = nn.Linear(n_embd, n_embd) if project else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    """Pozíciónként külön alkalmazott kis MLP: C → 4C → C.

    A figyelem az információcsere a pozíciók között; ez pedig a „feldolgozás”:
    minden pozíció a begyűjtött információt a saját helyén alakítja tovább.
    """

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Transformer-blokk: kommunikáció (figyelem), aztán számítás (feed-forward)."""

    def __init__(self, n_embd: int, block_size: int, cfg: dict):
        super().__init__()
        self.residual = cfg["residual"]
        self.sa = MultiHeadAttention(n_embd, cfg["n_head"], block_size, project=cfg["residual"])
        self.ffwd = FeedForward(n_embd) if cfg["ffwd"] else None
        # Pre-norm: a normalizálás a figyelem és a feed-forward ELŐTT történik (GPT-2 stílus).
        norm = (lambda: nn.LayerNorm(n_embd)) if cfg["layernorm"] else nn.Identity
        self.ln1, self.ln2 = norm(), norm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual:
            # x = x + f(x): a blokk csak egy „módosítást” ad hozzá a meglévő jelhez.
            # Visszafelé a gradiens az összeadáson akadálytalanul átfolyik a korai rétegekig.
            x = x + self.sa(self.ln1(x))
            if self.ffwd is not None:
                x = x + self.ffwd(self.ln2(x))
        else:
            x = self.sa(self.ln1(x))
            if self.ffwd is not None:
                x = self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, block_size: int, cfg: dict):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*(Block(n_embd, block_size, cfg) for _ in range(cfg["n_layer"])))
        self.ln_f = nn.LayerNorm(n_embd) if cfg["layernorm"] else nn.Identity()
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Kis kezdőértékek (GPT-2 / nanoGPT stílus): normális eloszlás, 0,02 szórással.

        Így a kezdeti logitok közel 0-k, a softmax közel egyenletes, és a kezdő loss ≈ ln V.
        (A bigramnál a standard normális kezdőérték miatt 4,94-ről indultunk 4,50 helyett.)
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B, T, C)  mi a karakter
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)  hol van
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, V)

        if targets is None:
            return logits, None
        B, T, V = logits.shape
        return logits, F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, generator=None) -> torch.Tensor:
        for _ in range(max_new_tokens):
            # A pozíció-táblázatnak csak block_size sora van: legfeljebb ennyi előzményt adhatunk át.
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(idx.device)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def estimate_loss(model, data: dict, args, device: str) -> dict:
    model.eval()
    out = {}
    for split, tokens in data.items():
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(tokens, args.batch_size, args.block_size, device)
            losses[k] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


def plot_attention(model: GPTLanguageModel, tok, device: str, stage: int) -> Path:
    """Minden réteg minden fejének figyelmi súlyai egy mondaton (sor: ki figyel, oszlop: kire)."""
    import matplotlib

    matplotlib.use("Agg")  # ablak nélküli rajzolás, csak fájlba
    import matplotlib.pyplot as plt

    model.eval()
    idx = torch.tensor([tok.encode(ATTENTION_TEXT)], device=device)
    model(idx)
    heads = [[h.last_attention[0].cpu() for h in block.sa.heads] for block in model.blocks]
    n_layer, n_head = len(heads), len(heads[0])
    labels = [c if c != " " else "␣" for c in ATTENTION_TEXT]

    fig, axes = plt.subplots(n_layer, n_head, figsize=(4.2 * n_head, 4.2 * n_layer), squeeze=False)
    for l in range(n_layer):
        for h in range(n_head):
            ax = axes[l][h]
            ax.imshow(heads[l][h], cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{l + 1}. réteg, {h + 1}. fej", fontsize=10)
            ax.set_xticks(range(len(labels)), labels, fontsize=5)
            ax.set_yticks(range(len(labels)), labels, fontsize=5)
    fig.suptitle(f"Figyelmi súlyok – {stage}. lépcső\nsor: ki figyel · oszlop: kire figyel", fontsize=12)
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"attention_stage{stage}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=sorted(STAGES), default=6)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps vagy cuda")
    parser.add_argument("--n-embd", type=int, default=128, help="beágyazási dimenzió (C)")
    parser.add_argument("--block-size", type=int, default=128, help="kontextus hossza")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--plot-attention", action="store_true", help="figyelemtérkép mentése az outputs/ mappába")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = pick_device(args.device)
    cfg = STAGES[args.stage]
    tok = load_tokenizer()
    data = {"train": load_tokens("train"), "val": load_tokens("val")}
    V = tok.vocab_size

    model = GPTLanguageModel(V, args.n_embd, args.block_size, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.stage}. lépcső: {cfg}")
    print(f"Eszköz: {device}   paraméterek: {n_params:,}")
    print(f"C={args.n_embd}  block={args.block_size}  batch={args.batch_size}  lépések={args.steps}  lr={args.lr}")
    print(f"Elvárt kezdő loss: ln {V} = {math.log(V):.4f}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_time = 0.0
    t0 = time.perf_counter()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            sync(device)
            train_time += time.perf_counter() - t0
            losses = estimate_loss(model, data, args, device)
            print(f"  lépés {step:>5}:  train {losses['train']:.4f}   val {losses['val']:.4f}", flush=True)
            t0 = time.perf_counter()
        if step == args.steps:
            break
        x, y = get_batch(data["train"], args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    ms_per_step = train_time / args.steps * 1000
    print(f"\nTanítási idő: {train_time:.1f} s  ({ms_per_step:.1f} ms/lépés, kiértékelés nélkül)")

    # Eredmény hozzáfűzése a közös naplóhoz, hogy a lépcsők később egy táblázatba gyűjthetők legyenek.
    OUTPUT_DIR.mkdir(exist_ok=True)
    record = dict(stage=args.stage, device=device, params=n_params, steps=args.steps,
                  train=round(losses["train"], 4), val=round(losses["val"], 4), ms_per_step=round(ms_per_step, 2))
    with (OUTPUT_DIR / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    if args.plot_attention and cfg["n_layer"] > 0:
        print(f"Figyelemtérkép: {plot_attention(model, tok, device, args.stage).relative_to(ROOT)}")

    print("\nGenerált szöveg (500 karakter):\n" + "-" * 60)
    gen = torch.Generator().manual_seed(SEED)
    context = torch.tensor([[tok.stoi["\n"]]], device=device)
    print(tok.decode(model.generate(context, 500, generator=gen)[0].tolist()))
    print("-" * 60)


if __name__ == "__main__":
    main()
