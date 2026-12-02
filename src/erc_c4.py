"""ERC, our IEMOCAP track: C4 = EXIST's kNN vote moved to the utterance, no network.

An utterance's prediction is the similarity-weighted mean of the soft labels of
its k most similar labelled training utterances from other dialogues
(erc_neighbors.py vectors), blended with the training prior with weight m:
p = (sum_j w_j q_j + m * prior) / (sum_j w_j + m), w_j = max(cos, 0).

k in {5, 10, 20, 50} and m in {0, 1, 5} are chosen on dev (leave one session
out on sessions 1-4, weighted F1); the chosen pair predicts session 5 once,
with sessions 1-4 as the pool. Deterministic: one prediction file, seed0.csv,
in the format of erc_train.py.

Usage:
    python src/erc_c4.py --text robertaft --wavlm_layer 17
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import erc_neighbors as en
from common import require, setup_stdout
from erc_train import CLASSES, load_feat

LF = chr(10)


def vote(vec, dia, y, soft, pool, query, k, m, prior):
    idx, sim = en.knn(vec[query], dia[query], vec[pool], dia[pool], k)
    w = np.maximum(sim, 0)[..., None]
    num = (w * soft[pool][idx]).sum(1) + m * prior
    return num / num.sum(1, keepdims=True)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances_official.csv")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--text", default="robertaft")
    ap.add_argument("--wavlm_layer", type=int, default=17)
    ap.add_argument("--out_root", default="runs/erc")
    a = ap.parse_args()
    cls = CLASSES["six"]
    df = pd.read_csv(a.utts, keep_default_na=False)
    df["y"] = df["six"].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
    ids = df.utt_id.to_numpy()
    feats = {"t": load_feat(Path(a.feat_dir) / f"feat_{a.text}.h5", ids),
             "a": load_feat(Path(a.feat_dir) / "feat_wavlm.h5", ids, layer=a.wavlm_layer)}
    vec = en.utt_vectors(feats, np.arange(len(df)))
    dia, y, ses = df.dialog.to_numpy(), df.y.to_numpy(), df.session.to_numpy()
    soft = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in df.soft], np.float32)
    lab = y >= 0
    tot = soft.sum(1, keepdims=True)
    soft = np.where(tot > 0, soft / np.maximum(tot, 1e-8), np.eye(len(cls), dtype=np.float32)[np.maximum(y, 0)])

    grid = [(k, m) for k in (5, 10, 20, 50) for m in (0.0, 1.0, 5.0)]
    dev = {}
    for k, m in grid:
        ps, ys = [], []
        for s in (1, 2, 3, 4):
            pool = np.flatnonzero(lab & (ses != s) & (ses != 5))
            query = np.flatnonzero(lab & (ses == s))
            prior = np.bincount(y[pool], minlength=len(cls)) / len(pool)
            ps.append(vote(vec, dia, y, soft, pool, query, k, m, prior))
            ys.append(y[query])
        dev[(k, m)] = float(f1_score(np.concatenate(ys), np.concatenate(ps).argmax(1), average="weighted"))
        print(f"dev k {k:2d} m {m:3.0f}: wF1 {dev[(k, m)]:.4f}")
    k, m = max(grid, key=lambda g: (dev[g], -g[0], -g[1]))
    print(f"chosen on dev: k {k}, m {m}")

    pool = np.flatnonzero(lab & (ses != 5))
    query = np.flatnonzero(lab & (ses == 5))
    require(len(query) > 0, "session 5 utterances")
    prior = np.bincount(y[pool], minlength=len(cls)) / len(pool)
    p = vote(vec, dia, y, soft, pool, query, k, m, prior)
    res = pd.DataFrame(p, columns=[f"p_{c}" for c in cls])
    res.insert(0, "utt_id", ids[query])
    res.insert(1, "session", 5)
    res.insert(2, "y", y[query])
    res["fold"] = 5
    out = Path(a.out_root) / f"iemocap_ours_{a.text}_wavlm{a.wavlm_layer}_six_test" / "C4"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "seed0.csv", index=False, float_format="%.5f", lineterminator=LF)
    (out / "summary.json").write_text(json.dumps({"chosen": {"k": k, "m": m},
                                                  "dev": {f"{kk}_{mm}": v for (kk, mm), v in dev.items()}},
                                                 indent=1) + LF, encoding="utf-8")
    print(f"-> {out}/seed0.csv")


if __name__ == "__main__":
    main()
