"""ERC: links from an utterance to training utterances of other dialogues, for
EXIST's between-example approaches moved to the dialogue (erc_graphs.py: B1,
B1N, B4; erc_c4.py: C4).

The vector of an utterance is its modalities' features, each L2-normalised,
concatenated (so every modality weighs the same in the cosine). The pool is the
labelled utterances of the fold's training dialogues; a query never links to
its own dialogue, so a training utterance cannot see its own label.

  knn(...)     the k most similar pool utterances per query: indices into the
               pool and cosine similarities
  themes(...)  k-means over the pool (EXIST's B4 clusters by the VLM target;
               here by the utterance vector): every query joins its nearest
               centre; a theme node holds the centre and the label
               distribution of its pool members
"""
from __future__ import annotations

import numpy as np

from common import require


def utt_vectors(feats: dict, rows: np.ndarray) -> np.ndarray:
    parts = []
    for m in sorted(feats):
        x = feats[m][rows].astype(np.float32)
        parts.append(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8))
    return (np.concatenate(parts, 1) / np.sqrt(len(parts))).astype(np.float32)


def knn(q: np.ndarray, q_dialog: np.ndarray, p: np.ndarray, p_dialog: np.ndarray, k: int,
        chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """q, p: unit vectors; returns (idx into p (N, k), cosine (N, k)), never from the query's dialogue."""
    require(len(p) > k, "pool larger than k", found=(len(p), k))
    idx = np.zeros((len(q), k), np.int64)
    sim = np.zeros((len(q), k), np.float32)
    for s in range(0, len(q), chunk):
        c = q[s:s + chunk] @ p.T
        c[q_dialog[s:s + chunk, None] == p_dialog[None, :]] = -np.inf
        top = np.argpartition(-c, k, axis=1)[:, :k]
        val = np.take_along_axis(c, top, 1)
        order = np.argsort(-val, axis=1)
        idx[s:s + chunk] = np.take_along_axis(top, order, 1)
        sim[s:s + chunk] = np.take_along_axis(val, order, 1)
    require(np.isfinite(sim).all(), "every query has k neighbours outside its dialogue")
    return idx, sim


def themes(p: np.ndarray, p_y: np.ndarray, n_classes: int, n_clusters: int, seed: int):
    """k-means on the pool: (centres (C, d), label distribution (C, n_classes))."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(p)
    dist = np.zeros((n_clusters, n_classes), np.float32)
    np.add.at(dist, (km.labels_, p_y), 1.0)
    dist /= np.maximum(dist.sum(1, keepdims=True), 1.0)
    return km.cluster_centers_.astype(np.float32), dist


def assign(q: np.ndarray, centres: np.ndarray) -> np.ndarray:
    c = centres / np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-8)
    return (q @ c.T).argmax(1)
