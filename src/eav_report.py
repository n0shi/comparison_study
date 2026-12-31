"""EAV: read the test probabilities of the finished approaches (eav_results.md,
"Reading the test").

Per approach the 30 folds are pooled (every scored segment once per seed):
accuracy and macro-F1 per seed and of the seed ensemble, per segment, per
recording (mean of its 4 segments) and per gender; then paired bootstrap over
subjects of the pre-written differences. Only aggregates are written:
outputs/eav/report/metrics.csv, differences.csv, confusion.csv.

Usage (Perun):
    python src/eav_report.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout
from eav_data import EMOS, segments

APPROACHES = ["C1", "W1", "W2", "C2", "C3", "W4", "W5", "W6", "C5", "C5alone"]
PAIRS = [(a, "C1") for a in APPROACHES[1:]] + [("W2", "C2"), ("W2", "C3"), ("W2", "C5"), ("W4", "W2"),
                                               ("W5", "W1"), ("W6", "W2"), ("C1", "C1_rep"),
                                               ("C5", "C5alone")]                                    # exploratory


def pooled(run: Path, n_rows: int, scored: np.ndarray) -> np.ndarray:
    """(seeds, n_rows, 5) test probabilities of one run folder; rows not scored stay zero."""
    seeds = sorted({f.stem.split("_s")[1] for f in run.glob("f??_s*.npz")})
    require(len(seeds) == 5, f"{run.name}: seeds", 5, len(seeds))
    p = np.zeros((len(seeds), n_rows, 5), np.float32)
    for k, s in enumerate(seeds):
        files = sorted(run.glob(f"f??_s{s}.npz"))
        require(len(files) == 30, f"{run.name} seed {s}: folds", 30, len(files))
        times = np.zeros(n_rows, int)
        for f in files:
            with np.load(f) as z:
                p[k, z["test_row"]] = z["test_p"]
                times[z["test_row"]] += 1
        require(bool((times == scored).all()), f"{run.name} seed {s}: every scored segment tested exactly once")
    return p


def confusions(y: np.ndarray, pred: np.ndarray, subject: np.ndarray, n: int) -> np.ndarray:
    """(subjects, 5, 5) counts of (true, predicted)."""
    return np.bincount(subject * 25 + y * 5 + pred, minlength=n * 25).reshape(n, 5, 5).astype(float)


def scores(c: np.ndarray) -> np.ndarray:
    """accuracy and macro-F1 of confusion matrices (..., 5, 5) -> (..., 2)."""
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(c.sum(-1) + c.sum(-2), 1)
    return np.stack([tp.sum(-1) / c.sum((-2, -1)), f1.mean(-1)], -1)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eav")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv", help="for the subjects' gender")
    ap.add_argument("--out", default="outputs/eav/report")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()

    meta = segments(pd.read_csv(a.splits))
    scored = ~meta.calib.to_numpy()
    require(int(scored.sum()) == 16128, "scored segments", 16128, int(scored.sum()))
    y = meta.label.to_numpy()[scored]
    subjects, subject = np.unique(meta.subject.to_numpy()[scored], return_inverse=True)
    n = len(subjects)
    sex = pd.read_csv(a.trials).drop_duplicates("subject").set_index("subject").gender
    gender = meta.subject.map(sex).to_numpy()[scored].astype(str)
    rec = meta[scored].groupby(["subject", "idx"], sort=False).ngroup().to_numpy()
    first = np.unique(rec, return_index=True)[1]
    require(bool((np.bincount(rec) == 4).all()), "4 segments per recording")

    rows, conf, ens = [], [], {}
    for name in APPROACHES + ["C1_rep"]:
        run = Path(a.runs) / (name if name.endswith("_rep") else f"{name}_tuned")
        p = pooled(run, len(meta), scored)[:, scored]
        per_seed = np.array([scores(confusions(y, q.argmax(1), subject, n).sum(0)) for q in p])
        e = p.mean(0)
        c = confusions(y, e.argmax(1), subject, n)
        ens[name] = c
        by_rec = np.zeros((len(first), 5))
        np.add.at(by_rec, rec, e / 4)
        r = scores(confusions(y[first], by_rec.argmax(1), subject[first], n).sum(0))
        row = dict(approach=name, acc=scores(c.sum(0))[0], macro_f1=scores(c.sum(0))[1],
                   seed_acc=per_seed[:, 0].mean(), seed_acc_sd=per_seed[:, 0].std(),
                   seed_f1=per_seed[:, 1].mean(), seed_f1_sd=per_seed[:, 1].std(), rec_acc=r[0], rec_macro_f1=r[1])
        for g in np.unique(gender):
            ids = np.unique(subject[gender == g])
            row[f"acc_{g}"], row[f"macro_f1_{g}"] = scores(c[ids].sum(0))
        rows.append(row)
        t = c.sum(0)
        conf += [dict(approach=name, true=EMOS[i], predicted=EMOS[j], n=int(t[i, j])) for i in range(5) for j in range(5)]

    draws = np.random.default_rng(2026).integers(0, n, (a.n_boot, n))       # the same subjects for every pair
    diffs = []
    for x, z in PAIRS:
        d = scores(ens[x][draws].sum(1)) - scores(ens[z][draws].sum(1))
        point = scores(ens[x].sum(0)) - scores(ens[z].sum(0))
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        diffs.append(dict(pair=f"{x} - {z}", acc=point[0], acc_lo=lo[0], acc_hi=hi[0],
                          macro_f1=point[1], macro_f1_lo=lo[1], macro_f1_hi=hi[1]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in (("metrics", rows), ("differences", diffs), ("confusion", conf)):
        pd.DataFrame(t).to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.4f"))
    print()
    print(pd.DataFrame(diffs).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
