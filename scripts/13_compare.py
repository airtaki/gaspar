"""7. fázis: a kísérletek összesítése a pontos kiértékelés (summary.json) alapján.

  - táblázat: val loss a teljes validációs szövegen, train loss, rés, eltérés az alapmodelltől;
    csúszóablakos val (teljes előzménnyel) és csak a versek szövegén mért val (az eltérés ezektől is);
  - zajszint: az azonos beállítású, csak a seedben eltérő futások szórása;
  - ábra: a loss a kontextuson belüli pozíció szerint (outputs/position_<címke>.png).

  uv run scripts/13_compare.py                    # minden kész kísérlet
  uv run scripts/13_compare.py --groups 0,3       # csak ezek a csoportok
  uv run scripts/13_compare.py --names gpt10m     # csak ezek a futások
  uv run scripts/13_compare.py --refresh          # a régi futások újraértékelése az új mérőszámokkal
  uv run scripts/13_compare.py --groups 9,11 --baseline bf16   # 8. fázis: tokenizálók a bf16 futáshoz képest

8. fázis: minden loss karakterenként (nat/karakter) szerepel, így a különböző tokenizálók összevethetők;
karakterszintű futásoknál ez ugyanaz, mint a tokenenkénti. A pozíció szerinti ábrán csak a karakterszintű
futások szerepelnek (más tokenizálónál a pozíció tokent jelent, nem karaktert).
"""

import argparse
import json
import math
import statistics

import matplotlib.pyplot as plt

from gaspar.checkpoint import CHECKPOINT_DIR
from gaspar.data import ROOT, pick_device
from gaspar.evaluate import summarize_run
from gaspar.experiments import BASELINE, EXPERIMENTS, describe

# Kategorikus színek rögzített sorrendben (színtévesztésre ellenőrzött paletta).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, GRID = "#333333", "#e5e5e5"


def load(name: str) -> dict | None:
    path = CHECKPOINT_DIR / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def position_bins(pos: list[float]) -> list[tuple[int, int, float]]:
    """Kettő hatványai szerinti sávok átlaga: [0], [1], [2–3], [4–7], … – egy-egy pozíció önmagában zajos."""
    bins, lo = [], 0
    while lo < len(pos):
        hi = min(len(pos), max(1, 2 * lo))
        bins.append((lo, hi - 1, statistics.mean(pos[lo:hi])))
        lo = hi
    return bins


def position_report(s: dict) -> None:
    bins = position_bins(s["val_by_position"])
    print(f"\nLoss a kontextuson belüli pozíció szerint ({s['name']}, val, sávátlagok):")
    print("  pozíció  " + "".join(f"{(str(lo) if lo == hi else f'{lo}–{hi}'):>9}" for lo, hi, _ in bins))
    print("  loss     " + "".join(f"{v:>9.3f}" for _, _, v in bins))


def plot_positions(summaries: list[dict], tag: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, s in enumerate(summaries):
        color = COLORS[i % len(COLORS)]
        series = [("val", s["val_by_position"], "-")]
        if len(summaries) == 1:
            series.append(("train", s["train_by_position"], "--"))
        for split, pos, ls in series:
            ax.plot(range(1, len(pos) + 1), pos, color=color, lw=0.8, ls=ls, alpha=0.3)
            bins = position_bins(pos)
            x = [math.sqrt((lo + 1) * (hi + 1)) for lo, hi, _ in bins]  # a sáv közepe logaritmikus skálán
            ax.plot(x, [v for _, _, v in bins], color=color, lw=2, ls=ls, marker="o", ms=8,
                    label=f"{s['name']} – {split}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("hány karaktert lát a modell (pozíció + 1); halvány vonal: pozíciónként, pontok: sávátlagok",
                  color=TEXT)
    ax.set_ylabel("loss (nat/karakter)", color=TEXT)
    ax.set_title("Mennyit segít a hosszabb előzmény?", color=TEXT)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    out = ROOT / "outputs" / f"position_{tag}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nÁbra: {out.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default=None)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--baseline", default=BASELINE, help="ehhez képest számoljuk az eltéréseket")
    parser.add_argument("--refresh", action="store_true",
                        help="a csúszóablakos/versszöveg-mérés nélküli futások újraértékelése (best.pt-ből)")
    args = parser.parse_args()

    if args.names:
        names = args.names
    else:
        groups = None if args.groups is None else {int(g) for g in args.groups.split(",")}
        names = [n for g, n, _, _ in EXPERIMENTS if groups is None or g in groups]
    if args.refresh:
        device = pick_device("auto")
        for name in names:
            old = load(name)
            if old and "val_sliding_char" not in old and (CHECKPOINT_DIR / name / "best.pt").exists():
                print(f"Újraértékelés: {name}", flush=True)
                summarize_run(CHECKPOINT_DIR / name, device)
    summaries = [s for s in map(load, names) if s]
    if not summaries:
        raise SystemExit("Nincs kész kísérlet (summary.json). Futtasd: uv run scripts/12_experiments.py")
    base = load(args.baseline)

    def num(value, fmt=".4f"):
        return "–" if value is None else format(value, fmt)

    def get(s, key):
        """Karakterenkénti érték, ha van (8. fázis); a régi összesítőkben csak a tokenenkénti, ami ott ugyanaz."""
        return s.get(f"{key}_char", s.get(key))

    def delta(s, key):
        if not base or s["name"] == args.baseline or get(s, key) is None or get(base, key) is None:
            return ""
        return f"{get(s, key) - get(base, key):+.4f}"

    # val: nem átfedő ablakok (átlagosan fél kontextus); csúszó: minden token ≥ 7/8 kontextussal;
    # vers: csúszóablakos, csak a versek szövegén (a különböző adatformák így összevethetők).
    # Minden érték nat/karakter; kar/t: átlagosan hány karakter egy token.
    print(f"{'futás':<12} {'cs.':>3}  {'változás':<24} {'param.':>6} {'kar/t':>5} {'leg.l.':>6} {'val':>7} "
          f"{'train':>6} {'rés':>6} {'Δ val':>7} {'csúszó':>7} {'Δ csúszó':>8} {'vers':>7} {'Δ vers':>7} {'perc':>5}")
    for s in summaries:
        group, label = describe(s["name"])
        minutes = s.get("train_minutes") or s.get("minutes") or float("nan")
        print(f"{s['name']:<12} {group:>3}  {label[:24]:<24} {s['params'] / 1e6:>5.1f}M "
              f"{s.get('chars_per_token', 1.0):>5.2f} {s['best_step']:>6} "
              f"{get(s, 'val'):>7.4f} {get(s, 'train'):>6.3f} {get(s, 'gap'):>6.3f} {delta(s, 'val'):>7} "
              f"{num(get(s, 'val_sliding')):>7} {delta(s, 'val_sliding'):>8} "
              f"{num(s.get('val_verse')):>7} {delta(s, 'val_verse'):>7} {minutes:>5.1f}")

    seeds = [load(n) for n in (BASELINE, "seed1", "seed2")]
    seeds = [s for s in seeds if s]
    if len(seeds) >= 2:
        vals = [s["val"] for s in seeds]
        print(f"\nZajszint ({len(vals)} seed): átlag {statistics.mean(vals):.4f}, szórás {statistics.stdev(vals):.4f}, "
              f"terjedelem {max(vals) - min(vals):.4f}")
        print("Ennél kisebb eltérés az alapmodelltől nem tekinthető valódi különbségnek.")

    summaries = [s for s in summaries if s.get("chars_per_token", 1.0) == 1.0]  # pozíció = karakter
    if not summaries:
        return
    for s in summaries:
        if s["name"] == args.baseline or len(summaries) == 1:
            position_report(s)
    if len(summaries) <= 3:
        tag = "_".join(s["name"] for s in summaries)
    elif args.groups:
        tag = "groups" + args.groups.replace(",", "")  # pl. groups045: nem írja felül egy másik csoport ábráját
    else:
        tag = f"{len(summaries)}runs"
    plot_positions(summaries, tag)


if __name__ == "__main__":
    main()
