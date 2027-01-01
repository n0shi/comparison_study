"""EAV: the official split, one model per subject (eav_results.md, rules E).

Per subject and class the speaking recordings are numbered in session order:
recordings 15-20 are the release's test part, 1-14 its training part; epochs are
chosen on recordings 9-12 (the last whole conversation inside the training
part). Default settings, no tuning; the calibration recordings give the zero
point and are left out. For comparison with the literature only: the test cuts
a conversation in two and sits at the end of the session.

Output: runs/eav/<A>_official/s<subject>_s<seed>.npz, outputs/eav/report/official.csv.

Usage:
    python src/eav_official.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import require, setup_stdout
from eav_train import Batcher, prepare, run_fold, save_run
from eav_tune import DEFAULT, SEEDS


def positions(meta: pd.DataFrame) -> np.ndarray:
    """0..19 per segment: its recording's number within (subject, emotion)."""
    rank = meta.groupby(["subject", "emotion"]).idx.rank(method="dense").to_numpy().astype(int) - 1
    require(int(rank.max()) == 19, "20 speaking recordings per subject and class", 19, int(rank.max()))
    return rank


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approaches", nargs="+", default=["C1", "W2", "C5"])
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--subjects", type=int, nargs="+", default=None)
    ap.add_argument("--out_root", default="runs/eav")
    ap.add_argument("--out", default="outputs/eav/report/official.csv")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = []
    for approach in a.approaches:
        meta, centred, edges, labels = prepare(approach, "eeg", "calib", a.features, a.splits)
        dims = {t: v.shape[-1] for t, v in centred.items()}
        pos, calib = positions(meta), meta.calib.to_numpy()
        out = Path(a.out_root) / f"{approach}_official"
        out.mkdir(parents=True, exist_ok=True)
        acc, f1 = [], []
        for s in a.subjects or sorted(meta.subject.unique()):
            rows = np.flatnonzero(meta.subject.to_numpy() == s)
            p, y = pos[rows], labels[rows]
            use = ~calib[rows]
            parts = {"test": use & (p >= 14), "val": use & (p >= 8) & (p < 12),
                     "train": use & ((p < 8) | (p == 12) | (p == 13))}
            require(int(parts["test"].sum()) == 120, "6 test recordings x 5 classes x 4 segments", 120,
                    int(parts["test"].sum()))
            x = {t: (v[rows] / (v[rows][parts["train"]].std(0) + 1e-6)).astype(np.float32) for t, v in centred.items()}
            batcher = Batcher(x, edges, device)
            probs = []
            for seed in SEEDS:
                path = out / f"s{s:02d}_s{seed}.npz"
                if not path.is_file():
                    save_run(path, run_fold(batcher, y, parts, dims, {**DEFAULT, "approach": approach,
                                                                      "epochs": 60, "patience": 10}, seed, device))
                with np.load(path) as z:
                    probs.append(z["test_p"])
                    truth = y[z["test_row"]]
            pred = np.mean(probs, 0).argmax(1)
            acc.append((pred == truth).mean())
            f1.append(f1_score(truth, pred, average="macro"))
            print(f"{approach} official subject {s}: accuracy {acc[-1]:.4f}", flush=True)
        table.append(dict(approach=approach, acc=np.mean(acc), acc_sd_subjects=np.std(acc), macro_f1=np.mean(f1)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(a.out, index=False, float_format="%.4f")
    print(pd.DataFrame(table).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
