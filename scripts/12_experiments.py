"""7. fázis: a kísérletek futtatása egymás után (gaspar/experiments.py).

Minden futás a 08_train.py-t indítja a megfelelő kapcsolókkal; a kimenet az outputs/train_<név>.log fájlba kerül.
  - Ha a futásnak már van summary.json-ja, kész: átugorja.
  - Ha van last.pt, de nincs summary.json, a futás megszakadt: onnan folytatja (--resume).
  - Az alapmodellnél (gpt10m) csak a pontos kiértékelést pótolja, ha hiányzik.
  - Sikeres futás után törli a last.pt-t (csak a folytatáshoz kell, 130 MB); a best.pt marad.
  - Ha a kísérlet egy még el nem készített adatváltozatot kér (--data-dir, lásd DATASETS), előbb elkészíti.

  uv run scripts/12_experiments.py --groups 0,1,2,3
  uv run scripts/12_experiments.py --list
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from gaspar.checkpoint import CHECKPOINT_DIR
from gaspar.data import ROOT, pick_device
from gaspar.evaluate import summarize_run
from gaspar.experiments import BASELINE, DATASETS, EXPERIMENTS

TRAIN = ROOT / "scripts" / "08_train.py"
PREPARE = ROOT / "scripts" / "02_prepare.py"
TOKENIZE = ROOT / "scripts" / "03_tokenize.py"
TOKENIZERS = ROOT / "scripts" / "14_tokenizers.py"


def ensure_dataset(flags: list[str]) -> bool:
    """Ha a kísérlet --data-dir-je egy még el nem készített adatváltozat, elkészíti. Siker esetén True."""
    if "--data-dir" not in flags:
        return True
    directory = flags[flags.index("--data-dir") + 1]
    if (ROOT / directory / "train.bin").exists():
        return True
    if Path(directory).name.startswith("tok_"):  # 8. fázis: a 14_tokenizers.py az összeset egyszerre elkészíti
        print(f"[{directory}] tokenizálók építése → outputs/tokenizers.log", flush=True)
        with (ROOT / "outputs" / "tokenizers.log").open("w", encoding="utf-8") as log:
            return subprocess.run([sys.executable, str(TOKENIZERS)], stdout=log, stderr=subprocess.STDOUT,
                                  cwd=ROOT).returncode == 0
    if directory not in DATASETS:
        print(f"Ismeretlen adatmappa: {directory} (nincs a DATASETS-ben)", flush=True)
        return False
    log_path = ROOT / "outputs" / f"prepare_{Path(directory).name}.log"
    print(f"[{directory}] adat előkészítése → {log_path.relative_to(ROOT)}", flush=True)
    # A közös szótár (data/prepared/vocab.json) miatt minden változat ugyanazokat a token-azonosítókat használja.
    steps = [
        [sys.executable, str(PREPARE), *DATASETS[directory], "--out-dir", directory],
        [sys.executable, str(TOKENIZE), "--data-dir", directory, "--vocab-from", "data/prepared/vocab.json"],
    ]
    with log_path.open("w", encoding="utf-8") as log:
        for cmd in steps:
            if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode != 0:
                print(f"[{directory}] HIBA, részletek: {log_path.relative_to(ROOT)}", flush=True)
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default="0,1,2,3", help="mely csoportok fussanak (vesszővel elválasztva)")
    parser.add_argument("--list", action="store_true", help="csak kilistázza a kísérleteket és az állapotukat")
    parser.add_argument("--keep-last", action="store_true", help="ne törölje a last.pt-t")
    args = parser.parse_args()
    groups = {int(g) for g in args.groups.split(",")}
    selected = [e for e in EXPERIMENTS if e[0] in groups]

    def status(name):
        d = CHECKPOINT_DIR / name
        if (d / "summary.json").exists():
            return "kész"
        if name == BASELINE and (d / "best.pt").exists():
            return "kiértékelés"
        if (d / "last.pt").exists():
            return "megszakadt"
        return "vár"

    for group, name, flags, label in selected:
        print(f"  {group}  {name:<12} {status(name):<11} {label}   {' '.join(flags)}")
    if args.list:
        return

    print()
    t_all = time.perf_counter()
    for group, name, flags, label in selected:
        run_dir = CHECKPOINT_DIR / name
        st = status(name)
        if st == "kész":
            continue
        if st == "kiértékelés":
            print(f"[{name}] pontos kiértékelés pótlása …", flush=True)
            s = summarize_run(run_dir, pick_device("auto"))
            print(f"[{name}] val {s['val']:.4f}", flush=True)
            continue

        if not ensure_dataset(flags):
            continue
        cmd = [sys.executable, str(TRAIN), "--name", name, *flags] + (["--resume"] if st == "megszakadt" else [])
        log_path = ROOT / "outputs" / f"train_{name}.log"
        log_path.parent.mkdir(exist_ok=True)
        print(f"[{name}] indul ({label}{', folytatás' if st == 'megszakadt' else ''}) → {log_path.relative_to(ROOT)}",
              flush=True)
        t0 = time.perf_counter()
        with log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        minutes = (time.perf_counter() - t0) / 60
        if result.returncode != 0 or not (run_dir / "summary.json").exists():
            print(f"[{name}] HIBA (kód {result.returncode}), részletek: {log_path.relative_to(ROOT)}", flush=True)
            continue
        if not args.keep_last:
            (run_dir / "last.pt").unlink(missing_ok=True)
        print(f"[{name}] kész, {minutes:.1f} perc", flush=True)
    print(f"\nÖsszesen {(time.perf_counter() - t_all) / 60:.1f} perc. Összesítés: uv run scripts/13_compare.py")


if __name__ == "__main__":
    main()
