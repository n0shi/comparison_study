"""ERC extension, step 3: linear probes per modality, no dialogue context.

What each frozen feature (erc_iemocap_features.py) knows about the emotion of
one utterance on its own: the floor every context / graph model starts from,
as the encoder probes were for EXIST.

Protocol: sessions 1-4 only, leave-one-session-out (4 folds; a fold holds out
both actors of a session, so no speaker is in train and evaluation). Session 5
is the test set and is not read here. StandardScaler + multinomial logistic
regression (C = 1, class_weight balanced off, as the literature reports
weighted F1). WavLM: every layer is probed and the best is reported, which is
selected on the same folds (exploration, slightly optimistic).

Metrics on the pooled out-of-fold predictions: weighted F1 (the literature's),
accuracy, macro F1, and cross-entropy against the evaluators' soft label
restricted to the setup's classes (utterances whose evaluators named none of
them are skipped for CE).

Usage:
    python src/erc_iemocap_probe.py --setup six
    python src/erc_iemocap_probe.py --setup four
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from common import require, setup_stdout

CLASSES = {"six": ["neu", "hap", "sad", "ang", "exc", "fru"], "four": ["neu", "hap", "sad", "ang"]}


def load(feat_dir: Path, name: str, ids: np.ndarray) -> np.ndarray:
    with h5py.File(feat_dir / f"feat_{name}.h5", "r") as h:
        fid = np.array([s.decode() for s in h["utt_id"][:]])
        x = h["x"][:].astype(np.float32)
    pos = pd.Series(np.arange(len(fid)), index=fid)
    require(set(ids) <= set(fid), f"feat_{name}.h5 covers every utterance", found=len(set(ids) - set(fid)))
    return x[pos[ids].to_numpy()]


def oof_proba(x: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    p = np.zeros((len(y), k))
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        sc = StandardScaler().fit(x[tr])
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(sc.transform(x[tr]), y[tr])
        p[np.ix_(te, clf.classes_)] = clf.predict_proba(sc.transform(x[te]))
    return p


def scores(p: np.ndarray, y: np.ndarray, soft: np.ndarray) -> dict:
    pred = p.argmax(1)
    ok = soft.sum(1) > 0
    q = soft[ok] / soft[ok].sum(1, keepdims=True)
    ce = float(-(q * np.log(np.clip(p[ok], 1e-7, 1))).sum(1).mean())
    return {"wF1": f1_score(y, pred, average="weighted"), "acc": accuracy_score(y, pred),
            "mF1": f1_score(y, pred, average="macro"), "CE_soft": ce}


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--setup", default="six", choices=list(CLASSES))
    a = ap.parse_args()

    cls = CLASSES[a.setup]
    df = pd.read_csv(a.utts, keep_default_na=False)
    df = df[(df[a.setup] != "") & (df.session < 5)].reset_index(drop=True)
    y = df[a.setup].map({c: i for i, c in enumerate(cls)}).to_numpy()
    soft = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in df.soft])
    ids, groups = df.utt_id.to_numpy(), df.session.to_numpy()
    print(f"{a.setup}: {len(df)} utterances in sessions 1-4, folds = sessions "
          f"{dict(pd.Series(groups).value_counts().sort_index())}")
    print("class shares", {c: round(float((y == i).mean()), 3) for i, c in enumerate(cls)})

    feat_dir = Path(a.feat_dir)
    have = {n for n in ["e5", "roberta", "wavlm"] if (feat_dir / f"feat_{n}.h5").is_file()}
    rows = []
    maj = np.zeros((len(y), len(cls)))
    maj[:, np.bincount(y).argmax()] = 1
    rows.append({"input": "majority class", **scores(np.clip(maj, 1e-7, 1), y, soft)})

    x = {n: load(feat_dir, n, ids) for n in have}
    best_layer = None
    if "wavlm" in x:
        per_layer = []
        for L in range(x["wavlm"].shape[1]):
            s = scores(oof_proba(x["wavlm"][:, L], y, groups, len(cls)), y, soft)
            per_layer.append({"layer": L, **s})
        lay = pd.DataFrame(per_layer)
        print("\nWavLM per layer (wF1):", " ".join(f"{int(r.layer)}:{r.wF1:.3f}" for r in lay.itertuples()))
        best_layer = int(lay.wF1.idxmax())
        x["wavlm"] = x["wavlm"][:, best_layer]
    for n in ["e5", "roberta", "wavlm"]:
        if n in x:
            label = f"wavlm L{best_layer}" if n == "wavlm" else n
            rows.append({"input": label, **scores(oof_proba(x[n], y, groups, len(cls)), y, soft)})
    for t in ["e5", "roberta"]:
        if t in x and "wavlm" in x:
            rows.append({"input": f"{t} + wavlm L{best_layer}",
                         **scores(oof_proba(np.hstack([x[t], x["wavlm"]]), y, groups, len(cls)), y, soft)})

    res = pd.DataFrame(rows)
    print(f"\nleave-one-session-out on sessions 1-4, {a.setup} classes (CE: lower is better)")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = feat_dir / f"probe_{a.setup}.csv"
    res.to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
