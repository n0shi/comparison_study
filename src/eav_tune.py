"""EAV: per-fold tuning, then the chosen trial with 5 seeds (eav_results.md).

For each fold: trials 0-15 with seed 42 (trial 0 = the default settings, 1-15
drawn once, the same for every approach; W4 also gets k = [4, 2, 8, 16][t mod 4]),
the best by validation weighted F1
(ties: the lower number), then that trial with seeds 42-46. Resumable: a run
whose file exists is not repeated. Only validation scores are read or printed.

Output: runs/eav/<A>_s<k>/f<ij>_s42.npz (trials) and
runs/eav/<A>_tuned/f<ij>_trial.json, f<ij>_s<seed>.npz (the chosen one).
--replica: no trials; each fold's chosen settings again with seeds 47-51 into
runs/eav/<A>_rep (the noise floor of eav_report.py).

Usage:
    python src/eav_tune.py --approach W2 --folds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import eav_graphs as eg
from common import require, setup_stdout
from eav_splits import fold
from eav_train import fold_batcher, prepare, run_fold, save_run

DEFAULT = dict(hidden=256, layers=2, dropout=0.3, feat_dropout=0.2, lr=1e-3, batch=128, weight_decay=0.01, loss="ce")
GRID = dict(hidden=[128, 256, 512], layers=[1, 2, 3], dropout=[0.1, 0.3, 0.5], feat_dropout=[0.0, 0.2, 0.4],
            lr=[3e-4, 1e-3, 3e-3], batch=[64, 128, 256], weight_decay=[0.01, 0.1], loss=["ce", "focal", "ce_swfc"])
SEEDS = [42, 43, 44, 45, 46]
REP_SEEDS = [47, 48, 49, 50, 51]


W4_KS = [4, 2, 8, 16]


def trials(n: int = 16, approach: str = "") -> list[dict]:
    rng = np.random.default_rng(2026)
    out = [dict(DEFAULT)]
    for _ in range(n - 1):
        out.append({k: v[rng.integers(len(v))] for k, v in GRID.items()})
    if approach == "W4":
        out = [{**t, "w4_k": W4_KS[j % len(W4_KS)]} for j, t in enumerate(out)]
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=eg.APPROACHES)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(30)))
    ap.add_argument("--eeg", default="eeg", help="chosen on validation: DE, mastoid reference")
    ap.add_argument("--zero", default="calib", choices=["calib", "subject"])
    ap.add_argument("--n_trials", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_root", default="runs/eav")
    ap.add_argument("--replica", action="store_true")
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta, centred, edges, labels = prepare(a.approach, a.eeg, a.zero, a.features, a.splits)
    dims = {t: v.shape[-1] for t, v in centred.items()}
    name = a.approach + a.tag
    root = Path(a.out_root)
    tuned = root / f"{name}_tuned"
    tuned.mkdir(parents=True, exist_ok=True)
    extra = dict(epochs=a.epochs, patience=a.patience, approach=a.approach)
    for f in a.folds:
        cell = f"f{f // 5}{f % 5}"
        parts = fold(meta, f // 5, f % 5)
        batcher = fold_batcher(centred, parts, edges, device)
        if a.replica:
            rep = root / f"{name}_rep"
            rep.mkdir(parents=True, exist_ok=True)
            chosen = json.loads((tuned / f"{cell}_trial.json").read_text(encoding="utf-8"))
            hp = {k: v for k, v in chosen.items() if k not in ("trial", "val_wF1", "scores")}
            for s in REP_SEEDS:
                path = rep / f"{cell}_s{s}.npz"
                if not path.is_file():
                    save_run(path, run_fold(batcher, labels, parts, dims, {**hp, **extra}, s, device))
                with np.load(path) as z:
                    print(f"{name}_rep {cell} trial {chosen['trial']} seed {s}: val wF1 {float(z['val_wF1']):.4f}", flush=True)
            continue
        scores = []
        for k, t in enumerate(trials(a.n_trials, a.approach)):
            path = root / f"{name}_s{k}" / f"{cell}_s42.npz"
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                save_run(path, run_fold(batcher, labels, parts, dims, {**t, **extra}, 42, device))
            with np.load(path) as z:
                scores.append(float(z["val_wF1"]))
            print(f"{name} {cell} trial {k}: val wF1 {scores[-1]:.4f}", flush=True)
        require(len(scores) == a.n_trials, "a score per trial", a.n_trials, len(scores))
        best = int(np.argmax(scores))
        chosen = trials(a.n_trials, a.approach)[best]
        (tuned / f"{cell}_trial.json").write_text(json.dumps({"trial": best, "val_wF1": scores[best],
                                                              "scores": scores, **chosen}) + "\n", encoding="utf-8")
        for s in SEEDS:
            path = tuned / f"{cell}_s{s}.npz"
            if not path.is_file():
                save_run(path, run_fold(batcher, labels, parts, dims, {**chosen, **extra}, s, device))
            with np.load(path) as z:
                print(f"{name} {cell} chosen trial {best} seed {s}: val wF1 {float(z['val_wF1']):.4f}", flush=True)


if __name__ == "__main__":
    main()
