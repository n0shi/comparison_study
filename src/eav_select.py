"""EAV: compare runs by their validation score only (test probabilities are not read).

Prints, per run folder under --out_root, the validation weighted F1 averaged
over the folds for each seed, their mean and spread, and the folds and seeds
covered.

Usage:
    python src/eav_select.py C1_eeg C1_eeg_car C1_cbramod
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import require, setup_stdout


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out_root", default="runs/eav")
    a = ap.parse_args()
    for name in a.runs:
        files = sorted((Path(a.out_root) / name).glob("f??_s*.npz"))
        require(len(files) > 0, f"{name}: runs in {a.out_root}")
        by_seed: dict[str, dict[str, float]] = {}
        for f in files:
            cell, seed = f.stem.split("_s")
            with np.load(f) as z:
                by_seed.setdefault(seed, {})[cell] = float(z["val_wF1"])
        cells = {tuple(sorted(v)) for v in by_seed.values()}
        require(len(cells) == 1, f"{name}: every seed covers the same folds", 1, len(cells))
        means = np.array([np.mean(list(v.values())) for _, v in sorted(by_seed.items())])
        print(f"{name:20s} val wF1 {means.mean():.4f}  seed spread {means.std():.4f}  "
              f"per seed {np.round(means, 4).tolist()}  folds {len(cells.pop())}  seeds {len(by_seed)}")


if __name__ == "__main__":
    main()
