"""EAV: read the test probabilities of the finished runs (eav_results.md).

Every run folder pools its folds (each scored segment once per seed). Per run:
accuracy and macro-F1 of the seed ensemble and per seed, per segment, per
recording (mean of its 4 segments) and per gender. Then the pre-written
differences, paired bootstrap over subjects; W2+C4, the conversation level
(four emotions), the band removal and the position control. Runs that are not
there yet are listed and skipped. Only aggregates are written, to
outputs/eav/report/.

Usage (Perun):
    python src/eav_report.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import require, setup_stdout
from eav_data import EMOS, segments
from eav_neighbors import groups
from eav_splits import fold

INSIDE = ["C1", "W1", "W2", "C2", "C3", "W4", "W5", "W6", "C5", "C5alone"]
MORE = ["C1t", "W2t", "RG", "RS", "B1", "B1N", "B3", "B4", "C4"]
EEG = ["C1_eeg", "W2_eeg", "W4_eeg", "C5_eeg", "DGCNN", "RGNN", "C1_eeg_eeg40", "W2_eeg_eeg40",
       "C1_eeg_listen", "W2_eeg_listen"]
SECOND = ["C1_subj", "W2_subj", "C5_subj", "C1_p2", "W2_p2", "C5_p2"]
PAIRS = ([(a, "C1") for a in INSIDE[1:]]
         + [("W2", "C2"), ("W2", "C3"), ("W2", "C5"), ("W4", "W2"), ("W5", "W1"), ("W6", "W2"), ("C5", "C5alone"),
            ("C1", "C1_rep"),
            ("W2t", "C1t"), ("C1t", "C1"), ("W2t", "C5"), ("W2t", "W2"),
            ("B1", "W2"), ("B1N", "W2"), ("B3", "W2"), ("B4", "W2"), ("B1", "B1N"), ("C4", "W2"), ("W2+C4", "W2"),
            ("B1", "W2+C4"), ("B1N", "W2+C4"), ("B3", "W2+C4"), ("B4", "W2+C4"),
            ("W2_eeg", "C1_eeg"), ("W4_eeg", "C1_eeg"), ("C5_eeg", "C1_eeg"), ("DGCNN", "W2_eeg"), ("RGNN", "W2_eeg"),
            ("C1_eeg_eeg40", "C1_eeg"), ("W2_eeg_eeg40", "W2_eeg"),
            ("C1_eeg_listen", "C1_eeg"), ("W2_eeg_listen", "W2_eeg"), ("C1_wavlm", "C1"),
            ("W2_subj", "C1_subj"), ("C5_subj", "C1_subj"), ("C5_subj", "W2_subj"),
            ("W2_p2", "C1_p2"), ("C5_p2", "C1_p2"), ("C5_p2", "W2_p2")])
REC_PAIRS = [("RG", "W2"), ("RS", "W2"), ("RG", "RS")]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def pooled(run: Path, n_rows: int, scored: np.ndarray, key: str = "test_p") -> np.ndarray:
    """(seeds, n_rows, 5) probabilities of one run folder; rows outside `scored` stay zero."""
    seeds = sorted({f.stem.split("_s")[1] for f in run.glob("f??_s*.npz")})
    n_folds = 6 if run.name.endswith(("_p2_tuned", "_p2_rep")) else 30
    p = np.zeros((len(seeds), n_rows, 5), np.float32)
    for k, s in enumerate(seeds):
        files = sorted(run.glob(f"f??_s{s}.npz"))
        require(len(files) == n_folds, f"{run.name} seed {s}: folds", n_folds, len(files))
        times = np.zeros(n_rows, int)
        for f in files:
            with np.load(f) as z:
                p[k, z["test_row"]] = z[key]
                times[z["test_row"]] += 1
        require(bool((times == scored).all()), f"{run.name} seed {s}: every scored segment tested exactly once")
    return p


def confusions(y: np.ndarray, pred: np.ndarray, subject: np.ndarray, n: int) -> np.ndarray:
    """(subjects, 5, 5) counts of (true, predicted)."""
    return np.bincount(subject * 25 + y * 5 + pred, minlength=n * 25).reshape(n, 5, 5).astype(float)


def scores(c: np.ndarray, first: int = 0) -> np.ndarray:
    """accuracy and macro-F1 of confusion matrices (..., 5, 5) over classes first..4 -> (..., 2)."""
    c = c[..., first:, first:]
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(c.sum(-1) + c.sum(-2), 1)
    return np.stack([tp.sum(-1) / c.sum((-2, -1)), f1.mean(-1)], -1)


def differences(conf: dict, pairs: list, draws: np.ndarray, first: int = 0, unit: str = "segment") -> list[dict]:
    out = []
    for x, z in pairs:
        if x not in conf or z not in conf:
            continue
        d = scores(conf[x][draws].sum(1), first) - scores(conf[z][draws].sum(1), first)
        point = scores(conf[x].sum(0), first) - scores(conf[z].sum(0), first)
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        out.append(dict(pair=f"{x} - {z}", unit=unit, acc=point[0], acc_lo=lo[0], acc_hi=hi[0],
                        macro_f1=point[1], macro_f1_lo=lo[1], macro_f1_hi=hi[1]))
    return out


def blend(w2: Path, c4: Path, n_rows: int, y: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """W2+C4: per fold and seed of W2, C4's weight chosen on validation."""
    seeds = sorted({f.stem.split("_s")[1] for f in w2.glob("f??_s*.npz")})
    p = np.zeros((len(seeds), n_rows, 5), np.float32)
    for k, s in enumerate(seeds):
        for f in sorted(w2.glob(f"f??_s{s}.npz")):
            cell = f.stem.split("_s")[0]
            with np.load(f) as a, np.load(c4 / f"{cell}_s42.npz") as b:
                require(bool((a["val_row"] == b["val_row"]).all() and (a["test_row"] == b["test_row"]).all()),
                        f"{cell}: W2 and C4 score the same rows")
                w = max(np.arange(1, 10) / 10, key=lambda w: f1_score(
                    y[a["val_row"]], ((1 - w) * a["val_p"] + w * b["val_p"]).argmax(1), average="weighted"))
                p[k, a["test_row"]] = (1 - w) * a["test_p"] + w * b["test_p"]
    return p


def position(meta: pd.DataFrame, y: np.ndarray) -> float:
    """1-NN on the recording's index: the training recordings' majority class at the nearest index."""
    rec = meta.iloc[::4].reset_index(drop=True)
    label, idx = y[::4], rec.idx.to_numpy()
    hit = total = 0
    for i in range(6):
        for j in range(5):
            parts = {k: v[::4] for k, v in fold(meta, i, j).items()}
            tr = parts["train"]
            count = np.zeros((idx.max() + 1, 5))
            np.add.at(count, (idx[tr], label[tr]), 1)
            have = np.flatnonzero(count.sum(1))
            nearest = have[np.abs(idx[parts["test"]][:, None] - have[None]).argmin(1)]
            hit += int((count[nearest].argmax(1) == label[parts["test"]]).sum())
            total += int(parts["test"].sum())
    return hit / total


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/eav")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv", help="for the subjects' gender")
    ap.add_argument("--out", default="outputs/eav/report")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    root = Path(a.runs)

    splits = pd.read_csv(a.splits)
    sex = pd.read_csv(a.trials).drop_duplicates("subject").set_index("subject").gender
    info = {}
    for task in ("speak", "listen"):
        meta = segments(splits, task)
        scored = ~meta.calib.to_numpy()
        require(int(scored.sum()) == 16128, f"{task}: scored segments", 16128, int(scored.sum()))
        _, subject = np.unique(meta.subject.to_numpy()[scored], return_inverse=True)
        rec = meta[scored].groupby(["subject", "idx"], sort=False).ngroup().to_numpy()
        require(bool((np.bincount(rec) == 4).all()), "4 segments per recording")
        info[task] = dict(meta=meta, scored=scored, y=meta.label.to_numpy(), subject=subject, rec=rec,
                          first=np.unique(rec, return_index=True)[1],
                          gender=meta.subject.map(sex).to_numpy()[scored].astype(str))
    n = 42

    wavlm = sorted(root.glob("C1_wavlm*_tuned"))
    folders = {name: root / f"{name}_tuned" for name in INSIDE + MORE + EEG + SECOND}
    folders["C1_rep"] = root / "C1_rep"
    folders["C1_wavlm"] = wavlm[0] if wavlm else root / "C1_wavlm_tuned"

    rows, confusion, conf, rec_conf, prob, bands, missing = [], [], {}, {}, {}, [], []

    def add(name: str, p: np.ndarray, t: dict) -> None:
        """p: (seeds, scored segments, 5)."""
        y, subject = t["y"][t["scored"]], t["subject"]
        per_seed = np.array([scores(confusions(y, q.argmax(1), subject, n).sum(0)) for q in p])
        e = p.mean(0)
        prob[name] = e
        c = confusions(y, e.argmax(1), subject, n)
        conf[name] = c
        by_rec = np.zeros((len(t["first"]), 5))
        np.add.at(by_rec, t["rec"], e / 4)
        rec_conf[name] = confusions(y[t["first"]], by_rec.argmax(1), subject[t["first"]], n)
        r = scores(rec_conf[name].sum(0))
        row = dict(run=name, seeds=len(p), acc=scores(c.sum(0))[0], macro_f1=scores(c.sum(0))[1],
                   seed_acc=per_seed[:, 0].mean(), seed_acc_sd=per_seed[:, 0].std(),
                   rec_acc=r[0], rec_macro_f1=r[1])
        for g in np.unique(t["gender"]):
            ids = np.unique(subject[t["gender"] == g])
            row[f"acc_{g}"], row[f"macro_f1_{g}"] = scores(c[ids].sum(0))
        rows.append(row)
        s = c.sum(0)
        confusion.extend(dict(run=name, true=EMOS[i], predicted=EMOS[j], n=int(s[i, j]))
                         for i in range(5) for j in range(5))

    def complete(name: str, run: Path) -> bool:
        have = len(list(run.glob("f??_s*.npz")))
        want = (1 if name == "C4" else 5) * (6 if name.endswith("_p2") else 30)
        if have != want:
            missing.append(f"{name} ({have}/{want})")
        return have == want

    for name, run in folders.items():
        t = info["listen" if name.endswith("_listen") else "speak"]
        if not complete(name, run):
            continue
        add(name, pooled(run, len(t["meta"]), t["scored"])[:, t["scored"]], t)
        if name in ("C1_eeg", "W2_eeg", "C5_eeg"):
            full = scores(conf[name].sum(0))
            for b, band in enumerate(BANDS):
                q = pooled(run, len(t["meta"]), t["scored"], f"test_p_drop{b}")[:, t["scored"]].mean(0)
                s = scores(confusions(t["y"][t["scored"]], q.argmax(1), t["subject"], n).sum(0))
                bands.append(dict(run=name, band_removed=band, acc=s[0], macro_f1=s[1],
                                  acc_change=s[0] - full[0], macro_f1_change=s[1] - full[1]))
    t = info["speak"]
    if "W2" in conf and "C4" in conf:
        add("W2+C4", blend(folders["W2"], folders["C4"], len(t["meta"]), t["y"], t["scored"])[:, t["scored"]], t)

    draws = np.random.default_rng(2026).integers(0, n, (a.n_boot, n))       # the same subjects for every pair
    diffs = differences(conf, PAIRS, draws) + differences(rec_conf, REC_PAIRS, draws, unit="recording")

    # conversation level: four emotions, the 16 segments of a conversation
    conv = {}
    g = groups(t["meta"], "V")
    emo = np.zeros(len(t["meta"]), bool)
    emo[g.ravel()] = True
    subject_all = np.unique(t["meta"].subject.to_numpy(), return_inverse=True)[1]

    def restricted(p: np.ndarray) -> np.ndarray:
        return confusions(t["y"][emo], p[emo, 1:].argmax(1) + 1, subject_all[emo], n)

    for name in ("W2", "RG", "RS"):
        if name in prob:
            full = np.zeros((len(t["meta"]), 5), np.float32)
            full[t["scored"]] = prob[name]
            conv[name] = restricted(full)
            if name == "W2":
                full[g.ravel()] = np.repeat(full[g].mean(1), g.shape[1], 0)
                conv["W2 conversation mean"] = restricted(full)
    for name in ("VG", "VS"):
        run = root / f"{name}_tuned"
        if complete(name, run):
            conv[name] = restricted(pooled(run, len(t["meta"]), emo).mean(0))
    conv_rows = [dict(run=k, acc=scores(c.sum(0), 1)[0], macro_f1=scores(c.sum(0), 1)[1]) for k, c in conv.items()]
    diffs += differences(conv, [("W2 conversation mean", "W2"), ("VG", "W2 conversation mean"),
                                ("VS", "W2 conversation mean"), ("VG", "VS")], draws, first=1, unit="4 emotions")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = [dict(control="position 1-NN", acc=position(t["meta"], t["y"]))]
    for name, table in (("metrics", rows), ("differences", diffs), ("confusion", confusion), ("conversation", conv_rows),
                        ("bands", bands), ("controls", extra)):
        pd.DataFrame(table).to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
    for table in (rows, diffs, conv_rows, bands, extra):
        if table:
            print(pd.DataFrame(table).to_string(index=False, float_format="%.4f"))
            print()
    print("not there yet:", ", ".join(missing) or "nothing")


if __name__ == "__main__":
    main()
