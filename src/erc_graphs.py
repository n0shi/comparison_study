"""ERC extension: dialogue graphs, one per dialogue, nodes = utterance x modality.

Node types: one per modality ("t" text, "a" audio), node i of a type = turn i
of the dialogue. Only the edges change between approaches (as in EXIST):

  C0       no graph and no graph layers (per-utterance MLP; erc_train.py)
  C5       no graph, a bidirectional GRU over the dialogue (context without edges)
  C1       the graph network with no edges at all
  W2       same       t_i <-> a_i (the same utterance in the other modality)
           context    within a modality, j -> i for 0 < |i - j| <= window, typed by
                      speaker and direction as DialogueGCN: self_past, self_fut,
                      other_past, other_fut ("self" = same speaker as i)
  W2nospk  W2 with the context typed only by direction (past, fut): what the
           speaker structure adds
  C3       W2 with an unbounded window: every pair of the dialogue, typed as W2
  C2       random edges: per dialogue and relation, as many as W2 has, between
           random node pairs of the relation's node types (seeded by dialogue)

Edge attribute (one value, every approach): |i - j| / (n_turns - 1), the
distance in the dialogue (0 for `same`), so C2 / C3 carry it as W2 does.
Edges are stored as (src_type, relation, dst_type) -> (2, E) int64.
"""
from __future__ import annotations

import zlib

import numpy as np

CTX_SPK = ["self_past", "self_fut", "other_past", "other_fut"]
CTX_DIR = ["past", "fut"]
GRAPH_APPROACHES = ["C1", "C2", "C3", "W2", "W2nospk"]
APPROACHES = ["C0", "C5"] + GRAPH_APPROACHES


def ctx_rels(approach: str) -> list[str]:
    return CTX_DIR if approach == "W2nospk" else CTX_SPK


def edge_types(approach: str, mods: list[str]) -> list[tuple[str, str, str]]:
    """Every edge type the approach can have (fixed per approach, so the network's
    modules do not depend on the dialogue)."""
    if approach not in GRAPH_APPROACHES or approach == "C1":
        return []
    out = [(m, r, m) for m in mods for r in ctx_rels(approach)]
    out += [(s, "same", d) for s in mods for d in mods if s != d]
    return out


def _context(spk: np.ndarray, window: float, typed: bool) -> dict[str, np.ndarray]:
    n = len(spk)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")     # j -> i
    ok = (i != j) & (np.abs(i - j) <= window)
    past = j < i
    same = spk[i] == spk[j]
    if typed:
        masks = {"self_past": ok & same & past, "self_fut": ok & same & ~past,
                 "other_past": ok & ~same & past, "other_fut": ok & ~same & ~past}
    else:
        masks = {"past": ok & past, "fut": ok & ~past}
    return {r: np.stack([j[m], i[m]]).astype(np.int64) for r, m in masks.items()}


def build(spk: np.ndarray, approach: str, mods: list[str], window: int, dialog: str = "") -> dict:
    """Edges of one dialogue: {edge_type: (edge_index (2, E), attr (E, 1))}."""
    n = len(spk)
    types = edge_types(approach, mods)
    if not types:
        return {}
    scale = max(n - 1, 1)
    base = "W2nospk" if approach == "W2nospk" else "W2"
    ctx = _context(spk, np.inf if approach == "C3" else window, typed=base == "W2")
    same = np.stack([np.arange(n), np.arange(n)]).astype(np.int64)
    out = {}
    for et in types:
        src, rel, dst = et
        ei = same if rel == "same" else ctx[rel]
        out[et] = ei
    if approach == "C2":                   # W2's counts, random pairs
        w2 = build(spk, "W2", mods, window)
        rng = np.random.default_rng(zlib.crc32(dialog.encode()))
        for et in types:
            e = w2[et][0].shape[1]
            s = rng.integers(0, n, e)
            d = rng.integers(0, n, e)
            if et[1] != "same" and n > 1:  # no self-loops within a modality, as W2
                clash = s == d
                d[clash] = (d[clash] + rng.integers(1, n, clash.sum())) % n
            out[et] = np.stack([s, d]).astype(np.int64)
    return {et: (ei, (np.abs(ei[0] - ei[1]) / scale).astype(np.float32)[:, None]) for et, ei in out.items()}


def stats(spk: np.ndarray, approach: str, mods: list[str], window: int, dialog: str = "") -> dict:
    """Edge count per relation (summed over modalities)."""
    c: dict[str, int] = {}
    for (s, r, d), (ei, _) in build(spk, approach, mods, window, dialog).items():
        c[r] = c.get(r, 0) + ei.shape[1]
    return c
