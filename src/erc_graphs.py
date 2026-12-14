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

EXIST's other approaches, moved to the dialogue (erc_results.md, "EXIST's graphs
on the dialogues: plan"):

  W1       modalities as nodes: only `same` (t_i <-> a_i), no context: does a
           graph between one utterance's modalities add anything over C1?
  W4       learned edges: `same` here; the context edges are chosen in the
           model (erc_train.py), top-k of a learned similarity among every
           pair of the dialogue, as EXIST's W4 among a video's nodes
  W5       hypergraph (star expansion): `same`, plus hyperedge nodes
           "hs" (one per speaker: all of that speaker's utterances) and "hw"
           (one per block of 5 consecutive turns); member -> hyperedge mean,
           hyperedge -> member messages (erc_train.py)
  B3       B1 with learned links (EXIST's B3): the B3_POOL nearest training
           utterances of other dialogues are candidates; a scorer in the model
           (a weighted cosine, 4 weight vectors, init = the plain cosine) keeps
           each turn's keep_k best, its score a second edge attribute
  B1, B1N, B4   W2 plus links to other dialogues' training utterances
           (erc_train.py with erc_neighbors.py): kNN neighbours with
           (B1) or without (B1N) their labels; B4 the utterance's theme
           (its k-means cluster of training utterances)

  W3       W2 with the context chosen by Qwen3-VL instead of the window
           (erc_w3_edges.py): per target turn i the earlier turns j it links
           (score 2, i - j <= cap) give j -> i (self_past / other_past) and
           i -> j (self_fut / other_fut), typed as W2; plus `same`
  W3rnd    control: per target turn as many earlier turns as W3 linked under the
           same cap, drawn at random from the same candidates (seeded by dialogue)

Edge attribute (one value, every approach): |i - j| / (n_turns - 1), the
distance in the dialogue (0 for `same`), so C2 / C3 carry it as W2 does.
Edges are stored as (src_type, relation, dst_type) -> (2, E) int64.
"""
from __future__ import annotations

import zlib

import numpy as np

CTX_SPK = ["self_past", "self_fut", "other_past", "other_fut"]
CTX_DIR = ["past", "fut"]
NBR_APPROACHES = ["B1", "B1N", "B3", "B4"]    # W2 + links to training utterances of other dialogues
B3_POOL = 50                                 # B3: candidates per turn (EXIST's pool); the model keeps keep_k
W3_APPROACHES = ["W3", "W3rnd"]               # context links chosen by the VLM (erc_w3_edges.py) / at random
GRAPH_APPROACHES = ["C1", "C2", "C3", "W2", "W2nospk", "W1", "W4", "W5"] + NBR_APPROACHES + W3_APPROACHES
APPROACHES = ["C0", "C5"] + GRAPH_APPROACHES
HYPER_BLOCK = 5                                # W5: turns per block hyperedge


def ctx_rels(approach: str) -> list[str]:
    return CTX_DIR if approach == "W2nospk" else CTX_SPK


def aux_types(approach: str) -> list[str]:
    """node types that are not modalities (no readout): hyperedges, neighbours, themes."""
    return {"W5": ["hs", "hw"], "B1": ["nb"], "B1N": ["nb"], "B3": ["nb"], "B4": ["th"]}.get(approach, [])


def edge_types(approach: str, mods: list[str]) -> list[tuple[str, str, str]]:
    """Every edge type the approach can have (fixed per approach, so the network's
    modules do not depend on the dialogue)."""
    if approach not in GRAPH_APPROACHES or approach == "C1":
        return []
    same = [(s, "same", d) for s in mods for d in mods if s != d]
    if approach in ("W1", "W4"):
        return same
    if approach == "W5":
        return same + [(h, "hyper", m) for h in ("hs", "hw") for m in mods]
    out = [(m, r, m) for m in mods for r in ctx_rels(approach)] + same
    if approach in ("B1", "B1N", "B3"):
        out += [("nb", "nbr", m) for m in mods]
    if approach == "B4":
        out += [("th", "theme", m) for m in mods]
    return out


def hyperedges(spk: np.ndarray, block: int = HYPER_BLOCK) -> dict[str, np.ndarray]:
    """W5 membership (2, K): row 0 = turn, row 1 = hyperedge index, for "hs" and "hw"."""
    n = len(spk)
    turns = np.arange(n)
    return {"hs": np.stack([turns, np.unique(spk, return_inverse=True)[1]]).astype(np.int64),
            "hw": np.stack([turns, turns // block]).astype(np.int64)}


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


def _linked(spk: np.ndarray, links: np.ndarray) -> dict[str, np.ndarray]:
    """W3: links (2, L) = (earlier j, target i) -> j -> i as past of i and i -> j as future of j, typed by speaker."""
    j, i = (links if links.size else np.zeros((2, 0), np.int64)).astype(np.int64)
    same = spk[j] == spk[i]
    return {"self_past": np.stack([j[same], i[same]]), "other_past": np.stack([j[~same], i[~same]]),
            "self_fut": np.stack([i[same], j[same]]), "other_fut": np.stack([i[~same], j[~same]])}


def random_links(links: np.ndarray, cap: int, dialog: str) -> np.ndarray:
    """W3rnd: per target turn as many earlier turns as W3 linked, drawn from the same cap."""
    rng = np.random.default_rng(zlib.crc32(("w3rnd" + dialog).encode()))
    tg, cnt = np.unique(links[1], return_counts=True) if links.size else (np.zeros(0, int), np.zeros(0, int))
    out = [(j, i) for i, c in zip(tg, cnt) for j in rng.choice(np.arange(max(0, i - cap), i), c, replace=False)]
    return np.array(out, np.int64).T.reshape(2, -1)


def build(spk: np.ndarray, approach: str, mods: list[str], window: int, dialog: str = "",
          links: np.ndarray | None = None, cap: int = 10) -> dict:
    """Edges of one dialogue: {edge_type: (edge_index (2, E), attr (E, 1))}.
    links (W3, W3rnd): (2, L) earlier turn j, target turn i, the VLM's links under the cap."""
    n = len(spk)
    types = edge_types(approach, mods)
    if not types:
        return {}
    scale = max(n - 1, 1)
    base = "W2nospk" if approach == "W2nospk" else "W2"
    if approach in W3_APPROACHES:
        assert links is not None, "W3 needs the links"
        ctx = _linked(spk, links if approach == "W3" else random_links(links, cap, dialog))
    else:
        ctx = _context(spk, np.inf if approach == "C3" else window, typed=base == "W2")
    same = np.stack([np.arange(n), np.arange(n)]).astype(np.int64)
    out = {}
    for et in types:
        src, rel, dst = et
        if rel in ("hyper", "nbr", "theme"):   # aux -> modality edges are built in erc_train.py
            continue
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


def stats(spk: np.ndarray, approach: str, mods: list[str], window: int, dialog: str = "",
          links: np.ndarray | None = None, cap: int = 10) -> dict:
    """Edge count per relation (summed over modalities)."""
    c: dict[str, int] = {}
    for (s, r, d), (ei, _) in build(spk, approach, mods, window, dialog, links, cap).items():
        c[r] = c.get(r, 0) + ei.shape[1]
    return c
