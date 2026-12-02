"""ERC, our MELD track: choose the WavLM layer with a linear probe, train -> dev.

For every hidden layer of outputs/erc/meld/feat_wavlm.h5 (mean over time,
erc_iemocap_features.py on the MELD table): StandardScaler + multinomial
logistic regression fitted on the training split, weighted F1 on dev. The test
split is not read. Prints the table and the chosen layer (ties: the lower).

Usage:
    python src/erc_meld_layer.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import require, setup_stdout


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/meld_utterances.csv")
    ap.add_argument("--feat", default="outputs/erc/meld/feat_wavlm.h5")
    a = ap.parse_args()
    df = pd.read_csv(a.utts, keep_default_na=False)
    with h5py.File(a.feat, "r") as h:
        fid = np.array([s.decode() for s in h["utt_id"][:]])
        x = h["x"][:]
    require((fid == df.utt_id.to_numpy()).all(), "feature rows follow the table")
    tr, dv = (df.split == "train").to_numpy(), (df.split == "dev").to_numpy()
    y = df.seven.to_numpy()
    rows = []
    for layer in range(x.shape[1]):
        sc = StandardScaler().fit(x[tr, layer].astype(np.float32))
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(x[tr, layer].astype(np.float32)), y[tr])
        f = f1_score(y[dv], clf.predict(sc.transform(x[dv, layer].astype(np.float32))), average="weighted")
        rows.append((layer, f))
        print(f"layer {layer:2d}: dev wF1 {f:.4f}", flush=True)
    best = max(rows, key=lambda r: (r[1], -r[0]))
    print(f"chosen layer {best[0]} (dev wF1 {best[1]:.4f})")
    Path(a.feat).with_name("wavlm_layer.txt").write_text(f"{best[0]}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
