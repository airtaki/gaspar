"""5. fázis: a tanítási napló (checkpoints/<name>/log.jsonl) kirajzolása.

Két grafikon:
  - fent: train és val loss a lépések függvényében (a túltanulás ott kezdődik,
    ahol a val loss elválik a train loss-tól, és nem csökken tovább)
  - lent: a tanulási ráta (bemelegítés + koszinuszos csökkentés)

Futás közben is használható: azt rajzolja ki, ami addig a naplóba került.

Futtatás:
  uv run scripts/09_plot_loss.py --name gpt10m
  uv run scripts/09_plot_loss.py --name gpt10m --name stage6check   # több futás egy ábrán
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gaspar.data import ROOT  # noqa: E402

CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", action="append", required=True, help="a futás neve (többször is megadható)")
    args = p.parse_args()

    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for i, name in enumerate(args.name):
        rows = [json.loads(line) for line in (CHECKPOINT_DIR / name / "log.jsonl").read_text().splitlines() if line]
        steps = [r["step"] for r in rows]
        color = f"C{i}"
        ax_loss.plot(steps, [r["train"] for r in rows], color=color, linestyle="--", label=f"{name} – train")
        ax_loss.plot(steps, [r["val"] for r in rows], color=color, label=f"{name} – val")
        ax_lr.plot(steps, [r["lr"] for r in rows], color=color)
        best = min(rows, key=lambda r: r["val"])
        ax_loss.scatter([best["step"]], [best["val"]], color=color, zorder=3)
        print(f"{name}: {len(rows)} mérés, legjobb val {best['val']:.4f} a {best['step']}. lépésnél, "
              f"utolsó: train {rows[-1]['train']:.4f}, val {rows[-1]['val']:.4f}")

    ax_loss.set_ylabel("loss (nat/karakter)")
    ax_loss.set_ylim(top=min(2.5, ax_loss.get_ylim()[1]))
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()
    ax_lr.set_ylabel("tanulási ráta")
    ax_lr.set_xlabel("lépés")
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"loss_{'_'.join(args.name)}.png"
    fig.savefig(path, dpi=150)
    print(f"Ábra: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
