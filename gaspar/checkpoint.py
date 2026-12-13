"""Tanított modell betöltése checkpointból.

A 08_train.py által mentett .pt fájl önmagában is elég a generáláshoz: benne van
a konfiguráció (GPTConfig), a súlyok és a szótár (a 8. fázistól a teljes tokenizáló) is.
"""

from pathlib import Path

import torch

from gaspar.data import ROOT
from gaspar.model import GPT, GPTConfig
from gaspar.tokenizer import CharTokenizer, tokenizer_from_dict

CHECKPOINT_DIR = ROOT / "checkpoints"


def checkpoint_path(name_or_path: str | Path, which: str = "best") -> Path:
    """'gpt10m' → checkpoints/gpt10m/best.pt; egy .pt fájl útvonala változatlanul marad."""
    path = Path(name_or_path)
    if path.suffix != ".pt":
        path = CHECKPOINT_DIR / path / f"{which}.pt"
    if not path.exists():
        raise SystemExit(f"Nincs ilyen checkpoint: {path}")
    return path


def load_model(name_or_path: str | Path, device: str = "cpu", which: str = "best"):
    """Visszaadja: (modell eval módban, tokenizáló, a checkpoint egyéb adatai)."""
    ckpt = torch.load(checkpoint_path(name_or_path, which), map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()  # kikapcsolja a dropoutot
    # A 8. fázistól a checkpoint a teljes tokenizálót tartalmazza; a régiekben csak a karakterlista van.
    tok = tokenizer_from_dict(ckpt["tokenizer"]) if "tokenizer" in ckpt else CharTokenizer(ckpt["vocab"])
    meta = {k: ckpt[k] for k in ("step", "train_loss", "val_loss", "best_val") if k in ckpt}
    return model, tok, meta
