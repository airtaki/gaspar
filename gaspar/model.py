"""A GPT-modell tiszta változata (a 07_transformer.py 6. lépcsője, éles tanításra felkészítve).

Eltérések a 6. lépcsőhöz képest:
  - A konfiguráció egy helyen van (GPTConfig), így a modell elmenthető és visszatölthető.
  - Kötegelt figyelem: egyetlen lineáris réteg számolja az összes fej q, k, v vektorát,
    a fejek pedig a tenzor egy külön dimenziójában futnak párhuzamosan. Matematikailag
    ugyanaz, mint külön Head-modulokkal, csak gyorsabb.
  - Opcionálisan a PyTorch beépített, optimalizált figyelőfüggvénye (scaled_dot_product_attention).
  - Dropout négy helyen: beágyazások után, a figyelmi súlyokon, a figyelem és a feed-forward kimenetén.
  - Kísérleti kapcsolók (7. fázis): ReLU helyett GELU a feed-forward rétegben; súlymegosztás a bemeneti
    beágyazás és a kimeneti réteg között.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 90
    block_size: int = 256  # kontextus hossza
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384  # C
    dropout: float = 0.2
    attention: str = "sdpa"  # "sdpa" (beépített) vagy "manual" (kézzel írt, mint a 4. fázisban)
    activation: str = "relu"  # "relu" vagy "gelu" (a GPT-2 óta ez a szokásos)
    tie_weights: bool = False  # a token-beágyazás és a kimeneti réteg ugyanazt a mátrixot használja


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "a beágyazási dimenziónak oszthatónak kell lennie a fejek számával"
        self.n_head = cfg.n_head
        self.attention = cfg.attention
        self.dropout = cfg.dropout
        # q, k, v mind a 3 × n_head fejre egyetlen mátrixszorzással.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)), persistent=False)
        self.last_attention = None  # csak "manual" módban töltődik ki (kirajzoláshoz)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        hs = C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)  # mindhárom (B, T, C)
        # (B, T, C) → (B, T, n_head, hs) → (B, n_head, T, hs): a fejek külön dimenzióba kerülnek
        q, k, v = (t.view(B, T, self.n_head, hs).transpose(1, 2) for t in (q, k, v))

        if self.attention == "sdpa":
            # Ugyanaz a számítás, egyetlen optimalizált függvényhívással.
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        else:
            att = q @ k.transpose(-2, -1) * hs**-0.5  # (B, nh, T, T)
            att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            self.last_attention = att.detach()
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, hs)

        # A fejek kimenetének egymás mellé fűzése: (B, nh, T, hs) → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU() if cfg.activation == "gelu" else nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.n_layer)))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)
        if cfg.tie_weights:
            # Súlymegosztás: a kimeneti réteg mátrixa (V × C) ugyanaz a paraméter, mint a token-beágyazásé
            # (V × C). Bemenetkor „karakter → vektor”, kimenetkor „vektor → mennyire hasonlít az egyes
            # karakterekhez”. Nagy szótárnál sok paramétert spórol; nálunk (90 × 384) csak ~35 ezret.
            self.lm_head.weight = self.token_embedding_table.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Kis kezdőértékek (GPT-2 stílus), hogy a kezdő loss ≈ ln V legyen."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"a sorozat ({T}) hosszabb a kontextusnál ({self.cfg.block_size})"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.token_embedding_table(idx) + self.position_embedding_table(pos))
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    def configure_optimizer(self, lr: float, weight_decay: float, betas: tuple[float, float]):
        """AdamW két paramétercsoporttal.

        Súlycsökkentés csak a mátrixokra (2D: lineáris rétegek, beágyazások) – ezek „bonyolítanak”.
        A bias-ok és a LayerNorm paraméterei (1D) nem kapnak súlycsökkentést.
        """
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    @torch.no_grad()
    def next_token_logits(self, idx: torch.Tensor) -> torch.Tensor:
        """A következő token logitjai (B, V). A kontextusból csak az utolsó block_size tokent látja."""
        logits, _ = self(idx[:, -self.cfg.block_size :])
        return logits[:, -1, :]

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ):
        """Tokenenként generál, és minden új tokent azonnal visszaad (yield), hogy ki lehessen írni.

        A húzás a CPU-n történik, a CPU-s véletlenszám-generátorral: így ugyanaz a seed
        minden eszközön ugyanazt a szöveget adja.
        """
        for _ in range(max_new_tokens):
            logits = self.next_token_logits(idx)
            probs = sampling_probs(logits, temperature, top_k, top_p)
            idx_next = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(idx.device)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next

    def generate(self, idx: torch.Tensor, max_new_tokens: int, **sampling) -> torch.Tensor:
        """A kontextus és az utána generált tokenek együtt, (B, T + max_new_tokens) alakban."""
        new = list(self.generate_stream(idx, max_new_tokens, **sampling))
        return torch.cat([idx, *new], dim=1) if new else idx


def sampling_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """A logitokból a húzáshoz használt valószínűségek. Sorrend: temperature → top-k → top-p.

    temperature: a logitokat elosztjuk vele. 1 = a modell saját eloszlása, < 1 élesebb,
                 > 1 laposabb, 0 = mindig a legvalószínűbb token (mohó dekódolás).
    top_k:       csak a k legvalószínűbb token maradhat.
    top_p:       csak a legvalószínűbb tokenek maradnak, amíg együttes valószínűségük el nem éri p-t.
    """
    if temperature < 0:
        raise ValueError("a temperature nem lehet negatív")
    if temperature == 0:
        # A határeset: minden valószínűség a legnagyobb logitú tokené.
        return F.one_hot(logits.argmax(dim=-1), logits.size(-1)).to(logits.dtype)

    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, [-1]]  # a k-adik legnagyobb logit
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)

    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        # Egy token kiesik, ha az előtte lévők már együtt elérték a p-t.
        # (A legvalószínűbb token így mindig bent marad.)
        before = sorted_probs.cumsum(dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(before >= top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs
