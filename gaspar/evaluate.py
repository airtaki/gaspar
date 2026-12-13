"""Pontos, determinisztikus kiértékelés – a kísérletek összehasonlításához.

A tanítás közbeni „val loss” 100 véletlen adagból becsült, ezért zajos. Itt a szöveget
egymást nem átfedő, block_size hosszú ablakokra vágjuk, és mindegyiken kiszámoljuk a loss-t;
így minden futás pontosan ugyanazokon a karaktereken, ugyanabban a kontextusban mérődik.

Egy ablakon belül az első karakter még szinte semmit nem lát a múltból, az utolsó a teljes
kontextust. A pozíció szerinti loss megmutatja, meddig javul a jóslás a hosszabb előzménnyel.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from gaspar.checkpoint import load_model
from gaspar.data import load_tokens


@torch.no_grad()
def evaluate(model, data: torch.Tensor, device: str, temps=(1.0,), max_windows: int | None = None,
             batch_size: int = 64) -> dict:
    """Visszaadja: {"loss": {T: átlagos loss}, "by_position": [átlagos loss a 0..block_size-1. pozíción] (T = 1)}.

    max_windows: ha megadjuk, ennyi ablakot veszünk, egyenletesen szétszórva a teljes szövegen
    (a 3,5 milliós tanítószövegen így gyorsabb).
    """
    was_training = model.training
    model.eval()
    T = model.cfg.block_size
    n_all = (len(data) - 1) // T
    n_windows = n_all if max_windows is None else min(max_windows, n_all)
    stride = (len(data) - 1) // n_windows
    starts = torch.arange(n_windows) * stride
    totals = {t: 0.0 for t in temps}
    by_position = torch.zeros(T)
    for i in range(0, n_windows, batch_size):
        s = starts[i : i + batch_size]
        x = torch.stack([data[j : j + T] for j in s]).to(device)
        y = torch.stack([data[j + 1 : j + T + 1] for j in s]).to(device)
        logits, _ = model(x)
        for t in temps:
            loss = F.cross_entropy((logits / t).transpose(1, 2), y, reduction="none")  # (B, T)
            totals[t] += loss.sum().item()
            if t == 1.0:
                by_position += loss.sum(dim=0).cpu()
    model.train(was_training)
    count = n_windows * T
    return {"loss": {t: totals[t] / count for t in temps}, "by_position": (by_position / n_windows).tolist()}


def summarize_run(run_dir: Path, device: str, extra: dict | None = None) -> dict:
    """A futás legjobb checkpointjának pontos kiértékelése → run_dir/summary.json.

    val: a teljes validációs szöveg; train: 1600 ablak (≈ 410 ezer karakter, a val méretével azonos).
    """
    model, _, meta = load_model(run_dir / "best.pt", device)
    ckpt_args = torch.load(run_dir / "best.pt", map_location="cpu")["args"]
    # A futás a saját adatmappáján értékelődik (a régi checkpointokban nincs data_dir → data/prepared).
    # Kisebb tanítószövegnél a train-loss a saját, kisebb tanítószövegén mér: így a rés a túltanulást mutatja.
    directory = ckpt_args.get("data_dir")
    val = evaluate(model, load_tokens("val", directory), device)
    train = evaluate(model, load_tokens("train", directory), device, max_windows=1600)
    log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line.strip()]
    summary = {
        "name": run_dir.name,
        "args": ckpt_args,
        "config": {k: getattr(model.cfg, k) for k in vars(model.cfg)},
        "params": model.num_params(),
        "best_step": meta.get("step"),
        "val_estimate": meta.get("val_loss"),
        "val": val["loss"][1.0],
        "val_bits": val["loss"][1.0] / math.log(2),
        "train": train["loss"][1.0],
        "gap": val["loss"][1.0] - train["loss"][1.0],
        "minutes": log[-1]["minutes"] if log else None,
        "val_by_position": val["by_position"],
        "train_by_position": train["by_position"],
        **(extra or {}),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
