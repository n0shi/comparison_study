"""EAV: links between segments of different people and lines (B1, B1N, B3, B4,
C4; eav_results.md, rules C), and the segment groups of the context approaches.

A segment's vector is each modality's mean over its 5 s, L2-normalised,
concatenated. The pool is the fold's training segments; a query never links to
its own subject or its own dialogue group, whatever its label.

Usage (C4, no network, all folds):
    python src/eav_neighbors.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import require, setup_stdout

KS, MS = [5, 10, 20, 50], [0.0, 1.0, 5.0]


def vectors(x: dict) -> np.ndarray:
    """x: {"eeg": (n, 30, 5 s x bands), "face": (n, 5, 768), "pro": (n, 5, F)}, already centred and scaled."""
    parts = []
    for t in ("eeg", "face", "pro"):
        v = x[t]
        v = v.reshape(len(v), 30, 5, -1).mean(2).reshape(len(v), -1) if t == "eeg" else v.mean(1)
        parts.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8))
    return (np.concatenate(parts, 1) / np.sqrt(len(parts))).astype(np.float32)


def knn(vec: np.ndarray, pool: np.ndarray, subject: np.ndarray, dgroup: np.ndarray, k: int,
        chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For every row: the k most similar pool rows (row numbers, cosines), best first."""
    idx = np.zeros((len(vec), k), np.int64)
    sim = np.zeros((len(vec), k), np.float32)
    p = vec[pool]
    for s in range(0, len(vec), chunk):
        c = vec[s:s + chunk] @ p.T
        c[(subject[s:s + chunk, None] == subject[pool][None]) | (dgroup[s:s + chunk, None] == dgroup[pool][None])] = -np.inf
        top = np.argpartition(-c, k, axis=1)[:, :k]
        val = np.take_along_axis(c, top, 1)
        order = np.argsort(-val, axis=1, kind="stable")
        idx[s:s + chunk] = pool[np.take_along_axis(top, order, 1)]
        sim[s:s + chunk] = np.take_along_axis(val, order, 1)
    require(bool(np.isfinite(sim).all()), "every query has k neighbours of another subject and dialogue group")
    return idx, sim


def theme_table(vec: np.ndarray, labels: np.ndarray, pool: np.ndarray, subject: np.ndarray, dgroup: np.ndarray,
                n_themes: int) -> np.ndarray:
    """B4: per row its theme's centre and the label distribution of the theme's pool
    members, leaving out those of the row's subject or dialogue group."""
    from erc_neighbors import assign, themes
    centres, _ = themes(vec[pool], labels[pool], 5, n_themes, seed=0)
    theme = assign(vec, centres)
    _, su = np.unique(subject, return_inverse=True)
    _, dg = np.unique(dgroup, return_inverse=True)
    count = np.zeros((n_themes, su.max() + 1, dg.max() + 1, 5))
    np.add.at(count, (theme[pool], su[pool], dg[pool], labels[pool]), 1.0)
    dist = count.sum((1, 2))[theme] - count.sum(2)[theme, su] - count.sum(1)[theme, dg] + count[theme, su, dg]
    dist /= np.maximum(dist.sum(1, keepdims=True), 1.0)
    return np.concatenate([centres[theme], dist], 1).astype(np.float32)


def groups(meta, level: str) -> np.ndarray:
    """(G, K) segment rows that are read together: "R" the 4 segments of a recording,
    "V" the 16 segments of a conversation (emotional recordings only), in time order."""
    if level == "R":
        g = np.arange(len(meta)).reshape(-1, 4)
    else:
        m = meta[meta.emotion != "neutral"]
        g = np.stack([d.sort_values(["idx", "seg"]).index.to_numpy()
                      for _, d in m.groupby(["subject", "emotion", "dialogue"], sort=True)])
        require(g.shape[1] == 16, "4 turns x 4 segments per conversation", 16, g.shape[1])
    require(bool((meta.emotion.to_numpy()[g] == meta.emotion.to_numpy()[g[:, :1]]).all()), "one emotion per group")
    return g


def vote(idx: np.ndarray, sim: np.ndarray, labels: np.ndarray, m: float, prior: np.ndarray) -> np.ndarray:
    w = np.maximum(sim, 0)[..., None]
    num = (w * np.eye(5)[labels[idx]]).sum(1) + m * prior
    return (num / np.maximum(num.sum(1, keepdims=True), 1e-8)).astype(np.float32)


def main() -> None:
    setup_stdout()
    from eav_splits import fold
    from eav_train import prepare, save_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--out", default="runs/eav/C4_tuned")
    a = ap.parse_args()
    meta, centred, _, labels = prepare("C1", "eeg", "calib", a.features, a.splits)
    subject, dgroup = meta.subject.to_numpy(), meta.dgroup.to_numpy()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        for j in range(5):
            parts = fold(meta, i, j)
            tr = np.flatnonzero(parts["train"])
            va, te = np.flatnonzero(parts["val"]), np.flatnonzero(parts["test"])
            vec = vectors({t: v / (v[tr].std(0) + 1e-6) for t, v in centred.items()})
            idx, sim = knn(vec, tr, subject, dgroup, max(KS))
            prior = np.bincount(labels[tr], minlength=5) / len(tr)
            best = None
            for k in KS:
                for m in MS:
                    s = f1_score(labels[va], vote(idx[va, :k], sim[va, :k], labels, m, prior).argmax(1), average="weighted")
                    if best is None or s > best[0]:
                        best = (s, k, m)
            s, k, m = best
            save_run(out / f"f{i}{j}_s42.npz", dict(
                val_p=vote(idx[va, :k], sim[va, :k], labels, m, prior), val_row=va,
                test_p=vote(idx[te, :k], sim[te, :k], labels, m, prior), test_row=te, val_wF1=s, k=k, m=m))
            print(f"C4 fold ({i},{j}): k {k} m {m} val wF1 {s:.4f}", flush=True)


if __name__ == "__main__":
    main()
