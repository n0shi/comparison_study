"""EAV floor: logistic regression on each frozen feature set, under the run protocols.

Recording level (features averaged over the 20 s), 5 classes. It is the floor
any network has to beat, and the check that no input but WavLM and the text
reads the words (a set that does loses much accuracy when the dialogues are new).

Protocols   subjects  new subjects (6 folds), the dialogues shared
            both      new subjects and new dialogues (30 folds, eav_splits.fold)
Zero point  calib     mean of the subject's neutral recordings of iterations 1-4,
                      scale from the training rows
            subject   z-score over all the subject's recordings (uses test data)
Calibration recordings are never trained on or scored.

Writes outputs/eav/floor.csv. Usage:
    sbatch cluster/eav_floor.slurm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import require, setup_stdout
from eav_splits import fold

EMOS = ["neutral", "anger", "happiness", "sadness", "calmness"]


def load(root: Path, name: str, speak: np.ndarray) -> np.ndarray:
    """Recording-level matrix, rows in (subject, idx) order; audio sets are speaking only."""
    out = []
    for s in range(1, 43):
        if name == "prosody":
            out.append(np.load(root / "prosody" / f"s{s:02d}_prosody.npy").mean(1))
        elif name == "wavlm20":
            out.append(np.load(root / "audio" / f"s{s:02d}_wavlm.npy", mmap_mode="r")[:, :, 20].astype(np.float32).mean(1))
        elif name == "face":
            out.append(np.load(root / "face" / f"s{s:02d}_face.npy").astype(np.float32).mean(1))
        else:
            folder = "eeg_car" if name == "eeg_car" else "eeg"  # average reference or as recorded
            out.append(np.load(root / folder / f"s{s:02d}_de.npy").mean(1))  # (200, 30, 6)
    x = np.concatenate(out)
    if name.startswith("eeg"):
        bands = {"eeg": [0, 1, 2, 3, 4], "eeg_car": [0, 1, 2, 3, 4], "eeg_1_13": [0, 1, 2], "eeg_gamma": [4]}[name]
        x = x[..., bands].reshape(len(x), -1)
    if len(x) == len(speak):
        return x
    require(len(x) == speak.sum(), f"{name}: rows", int(speak.sum()), len(x))
    full = np.full((len(speak), x.shape[1]), np.nan, np.float32)
    full[speak] = x
    return full


def predict(d: pd.DataFrame, y: np.ndarray, protocol: str, fit) -> np.ndarray:
    pred = np.full(len(d), -1)
    if protocol == "subjects":
        for i in range(6):
            te = (d.sgroup == i).to_numpy() & ~d.calib.to_numpy()
            tr = (d.sgroup != i).to_numpy() & ~d.calib.to_numpy()
            pred[te] = fit(tr, te)
    else:
        for i in range(6):
            for j in range(5):
                f = fold(d, i, j)
                pred[f["test"]] = fit(f["train"], f["test"])
    return pred


def run(d: pd.DataFrame, X: np.ndarray, protocol: str, zero: str, C: float) -> np.ndarray:
    y = d.emotion.map({e: i for i, e in enumerate(EMOS)}).to_numpy()
    X = X.astype(np.float64).copy()
    subj, calib = d.subject.to_numpy(), d.calib.to_numpy()
    for s in np.unique(subj):
        m = subj == s
        ref = X[m & calib] if zero == "calib" else X[m]
        X[m] -= ref.mean(0)
        if zero == "subject":
            X[m] /= X[m].std(0) + 1e-6

    def fit(tr, te):
        sd = X[tr].std(0) + 1e-6 if zero == "calib" else 1.0
        return LogisticRegression(C=C, max_iter=2000).fit(X[tr] / sd, y[tr]).predict(X[te] / sd)

    return predict(d, y, protocol, fit)


def run_text(d: pd.DataFrame, text: np.ndarray, protocol: str) -> np.ndarray:
    y = d.emotion.map({e: i for i, e in enumerate(EMOS)}).to_numpy()

    def fit(tr, te):
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        return LogisticRegression(C=10, max_iter=3000).fit(v.fit_transform(text[tr]), y[tr]).predict(v.transform(text[te]))

    return predict(d, y, protocol, fit)


def score(d: pd.DataFrame, pred: np.ndarray, **key) -> dict:
    y = d.emotion.map({e: i for i, e in enumerate(EMOS)}).to_numpy()
    m = pred >= 0
    rec = {e: (pred[m & (y == k)] == k).mean() for k, e in enumerate(EMOS)}
    row = dict(**key, n=int(m.sum()), acc=float((pred[m] == y[m]).mean()), balanced=float(np.mean(list(rec.values()))))
    print(" ".join(f"{v}" for v in key.values()), f"acc {row['acc']:.3f} balanced {row['balanced']:.3f}", flush=True)
    return row


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--asr", default="outputs/eav/asr/eav_asr.jsonl")
    ap.add_argument("--out", default="outputs/eav/floor.csv")
    a = ap.parse_args()
    d = pd.read_csv(a.splits).sort_values(["subject", "idx"]).reset_index(drop=True)
    speak = (d.task == "speak").to_numpy()
    sp = d[speak].reset_index(drop=True)
    listen = d[~speak].reset_index(drop=True)
    root = Path(a.features)
    Cs = {"prosody": 1.0, "face": 0.003, "eeg": 0.01, "eeg_car": 0.01, "eeg_1_13": 0.01, "eeg_gamma": 0.01, "wavlm20": 0.003}
    full = {n: load(root, n, speak) for n in Cs}
    rows = []
    for protocol in ("subjects", "both"):
        for zero in ("calib", "subject"):
            for name, C in Cs.items():
                pred = run(sp, full[name][speak], protocol, zero, C)
                rows.append(score(sp, pred, task="speak", features=name, protocol=protocol, zero=zero))
            X = np.concatenate([full[n][speak] for n in ("prosody", "face", "eeg")], 1)
            rows.append(score(sp, run(sp, X, protocol, zero, 0.003), task="speak", features="prosody+face+eeg",
                              protocol=protocol, zero=zero))
            for name in ("face", "eeg", "eeg_car", "eeg_1_13"):
                pred = run(listen, full[name][~speak], protocol, zero, Cs[name])
                rows.append(score(listen, pred, task="listen", features=name, protocol=protocol, zero=zero))
            X = np.concatenate([full[n][~speak] for n in ("face", "eeg")], 1)
            rows.append(score(listen, run(listen, X, protocol, zero, 0.003), task="listen", features="face+eeg",
                              protocol=protocol, zero=zero))
        asr = {(r["subject"], r["idx"]): r["text"].lower() for r in map(json.loads, open(a.asr, encoding="utf-8"))}
        text = np.array([asr[(r.subject, r.idx)] for r in sp.itertuples()])
        rows.append(score(sp, run_text(sp, text, protocol), task="speak", features="text", protocol=protocol, zero="-"))
    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)
    print(res.pivot_table(index=["task", "features"], columns=["protocol", "zero"], values="acc").round(3).to_string())


if __name__ == "__main__":
    main()
