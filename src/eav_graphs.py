"""EAV: the graph of one 5-s segment. Nodes are the same for every approach; only
the edges change.

Nodes: 30 electrodes ("eeg", features: 5 s x 5 bands), 5 seconds of face
("face") and 5 seconds of voice ("pro").

  C1   no edges
  W1   only between modalities: face and voice of the same second, every
       electrode with every second of face and voice
  W2   W1 plus, inside EEG, scalp neighbours (4 nearest, symmetric) and
       left-right homologues; inside face and voice, consecutive seconds typed
       past / future
  C3   every pair, typed as W2 (all electrode pairs as neighbours, all second
       pairs as past / future, all face-voice second pairs)
  C2   as many edges per relation as W2, between random node pairs of the
       relation's types, drawn per segment (seeded by subject, recording, seg)
  W4   W1; the edges inside each modality are learned in the model
       (eav_train.py: top-k of a learned cosine, per layer)
  W5   W1 plus 10 hyperedge nodes ("h"): 7 scalp regions and 3 modalities
  W6   W2 without the edges between EEG and face / voice (two streams)
  C5   no graph; eav_train.py runs a BiGRU over the 5 seconds
  C5alone  C5 with the BiGRU reading every second on its own (control)
  C1t, W2t  a node per second: "eegt" = 150 electrode-seconds instead of the
       30 electrodes; W2t links neighbours and homologues within a second,
       consecutive seconds, and the modalities of the same second
  RG, RS, VG, VS  W2's edges; eav_train.py adds context over the segments of a
       recording (R) or conversation (V), graph (G) or BiGRU (S)
  B1, B1N, B3, B4  W2 plus neighbour or theme nodes (eav_train.py builds their edges)
  DGCNN, RGNN  literature EEG models (eav_train.py), their own adjacency

Edge attribute (one value): scalp distance / 2 between electrodes, |t - t'| / 4
between seconds, 0 between modalities.
"""
from __future__ import annotations

import zlib

import numpy as np

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4",
            "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
# 10-20 positions on a unit head seen from above (x right, y front)
XY = np.array([(-.31, .95), (.31, .95), (-.81, .59), (-.39, .52), (0, .50), (.39, .52), (.81, .59), (-.62, .27),
               (-.21, .25), (.21, .25), (.62, .27), (-1, 0), (-.50, 0), (0, 0), (.50, 0), (1, 0), (-.62, -.27),
               (-.21, -.25), (.21, -.25), (.62, -.27), (-.81, -.59), (-.39, -.52), (0, -.50), (.39, -.52),
               (.81, -.59), (-.70, -.90), (-.31, -.95), (0, -1), (.31, -.95), (.70, -.90)], np.float32)
HOMOLOGUES = [("Fp1", "Fp2"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"), ("FC1", "FC2"), ("T7", "T8"),
              ("C3", "C4"), ("CP5", "CP6"), ("CP1", "CP2"), ("P7", "P8"), ("P3", "P4"), ("O1", "O2"), ("PO9", "PO10")]
REGIONS = [("Fp", "F"), ("FC",), ("C",), ("T",), ("CP",), ("P",), ("PO", "O")]   # by the letters of the name
N_NODES = {"eeg": 30, "face": 5, "pro": 5, "h": len(REGIONS) + 3,                # h: W5's hyperedges
           "eegt": 150}
K_NEIGHBOURS = 4
CONTEXT = ["RG", "RS", "VG", "VS"]          # W2 plus context over several segments
BETWEEN = ["B1", "B1N", "B3", "B4"]         # W2 plus nodes from training examples
ANCHORS = ["DGCNN", "RGNN"]                 # EEG only
APPROACHES = ["C1", "W1", "W2", "C2", "C3", "W4", "W5", "W6", "C5", "C5alone",
              "C1t", "W2t"] + CONTEXT + BETWEEN + ANCHORS
RELATIONS = [("eeg", "adj", "eeg"), ("eeg", "hom", "eeg"),
             ("face", "past", "face"), ("face", "fut", "face"), ("pro", "past", "pro"), ("pro", "fut", "pro"),
             ("face", "same", "pro"), ("pro", "same", "face"),
             ("eeg", "cross", "face"), ("face", "cross", "eeg"), ("eeg", "cross", "pro"), ("pro", "cross", "eeg")]
INSIDE = {"adj", "hom", "past", "fut"}


def _pairs(mask: np.ndarray) -> np.ndarray:
    """(2, E) of (src, dst) where mask[src, dst]."""
    return np.stack(np.nonzero(mask)).astype(np.int64)


def _attr(rel: tuple, ei: np.ndarray) -> np.ndarray:
    src, name, dst = rel
    if src == "eeg" and dst == "eeg":
        a = np.linalg.norm(XY[ei[0]] - XY[ei[1]], axis=1) / 2
    elif src == "eegt" and dst == "eegt":
        a = (np.linalg.norm(XY[ei[0] % 30] - XY[ei[1] % 30], axis=1) / 2 if name in ("adj", "hom")
             else np.abs(ei[0] // 30 - ei[1] // 30) / 4)
    elif src == dst:
        a = np.abs(ei[0] - ei[1]) / 4
    else:
        a = np.zeros(ei.shape[1])
    return a.astype(np.float32)[:, None]


def hyperedges() -> dict[tuple, np.ndarray]:
    """W5: {("h", "hyper", type): (2, E) of (hyperedge, member)}."""
    letters = [c.rstrip("z0123456789") for c in CHANNELS]
    region = [next(r for r, names in enumerate(REGIONS) if s in names) for s in letters]
    out = {}
    for m, t in enumerate(("eeg", "face", "pro")):
        mem = [(len(REGIONS) + m, i) for i in range(N_NODES[t])]
        if t == "eeg":
            mem += [(r, i) for i, r in enumerate(region)]
        out[("h", "hyper", t)] = np.array(mem, np.int64).T
    return out


def time_edges() -> dict[tuple, np.ndarray]:
    """W2t: electrode-second node = second * 30 + channel."""
    base = edges("W2")
    t = np.arange(5)
    past = (t[:, None] - t[None]) == -1          # the source is the second before
    out = {}
    for name in ("adj", "hom"):
        ei = base[("eeg", name, "eeg")]
        out[("eegt", name, "eegt")] = np.concatenate([ei + s * 30 for s in t], 1)
    for name, m in (("past", past), ("fut", past.T)):
        a, b = np.nonzero(m)
        out[("eegt", name, "eegt")] = np.stack([(a[:, None] * 30 + np.arange(30)).ravel(),
                                                (b[:, None] * 30 + np.arange(30)).ravel()]).astype(np.int64)
        for typ in ("face", "pro"):
            out[(typ, name, typ)] = _pairs(m)
    for typ in ("face", "pro"):
        other = "pro" if typ == "face" else "face"
        out[(typ, "same", other)] = _pairs(np.eye(5, dtype=bool))
        node, sec = np.arange(150), np.arange(150) // 30
        out[("eegt", "cross", typ)] = np.stack([node, sec]).astype(np.int64)
        out[(typ, "cross", "eegt")] = np.stack([sec, node]).astype(np.int64)
    return out


def edges(approach: str) -> dict[tuple, np.ndarray]:
    """{relation: (2, E)} of one segment; C2 returns W2's (the counts it draws)."""
    assert approach in APPROACHES, approach
    if approach in ("C1", "C5", "C5alone", "C1t", *ANCHORS):
        return {}
    if approach in CONTEXT + BETWEEN:
        return edges("W2")
    if approach == "W2t":
        return time_edges()
    if approach == "W4":
        return edges("W1")
    if approach == "W5":
        return {**edges("W1"), **hyperedges()}
    if approach == "W6":
        return {r: e for r, e in edges("W2").items() if r[1] != "cross"}
    dist = np.linalg.norm(XY[:, None] - XY[None], axis=2)
    near = np.zeros((30, 30), bool)
    for i in range(30):
        near[i, np.argsort(dist[i])[1:K_NEIGHBOURS + 1]] = True
    near |= near.T
    hom = np.zeros((30, 30), bool)
    for a, b in HOMOLOGUES:
        hom[CHANNELS.index(a), CHANNELS.index(b)] = hom[CHANNELS.index(b), CHANNELS.index(a)] = True
    t = np.arange(5)
    past = t[:, None] < t[None]          # src earlier than dst: a message from the past
    full = approach == "C3"
    step = np.abs(t[:, None] - t[None]) == 1
    out = {}
    for rel in RELATIONS:
        src, name, dst = rel
        if approach == "W1" and name in INSIDE:
            continue
        if name == "adj":
            m = ~np.eye(30, dtype=bool) if full else near
        elif name == "hom":
            m = hom
        elif name in ("past", "fut"):
            m = (past if name == "past" else past.T) & (True if full else step)
        elif name == "same":
            m = np.ones((5, 5), bool) if full else np.eye(5, dtype=bool)
        else:
            m = np.ones((N_NODES[src], N_NODES[dst]), bool)
        out[rel] = _pairs(m)
    return out


def segment_edges(approach: str, keys: list[tuple]) -> dict[tuple, tuple[np.ndarray, np.ndarray]]:
    """{relation: (edge_index, edge_attr)}; shared by all segments ((2, E), (E, 1)), except C2:
    one draw per segment key ((n, 2, E), (n, E, 1))."""
    base = edges("W2" if approach == "C2" else approach)
    if approach != "C2":
        return {r: (ei, _attr(r, ei)) for r, ei in base.items()}
    out = {r: (np.zeros((len(keys), 2, ei.shape[1]), np.int64), np.zeros((len(keys), ei.shape[1], 1), np.float32))
           for r, ei in base.items()}
    for g, key in enumerate(keys):
        rng = np.random.default_rng(zlib.crc32(("c2" + "-".join(map(str, key))).encode()))
        for r, ei in base.items():
            src, _, dst = r
            e = ei.shape[1]
            s, d = rng.integers(0, N_NODES[src], e), rng.integers(0, N_NODES[dst], e)
            if src == dst:  # no self-loops, as W2
                clash = s == d
                d[clash] = (d[clash] + rng.integers(1, N_NODES[src], clash.sum())) % N_NODES[src]
            out[r][0][g] = np.stack([s, d])
            out[r][1][g] = _attr(r, out[r][0][g])
    return out


def main() -> None:
    for a in APPROACHES:
        print(a, {f"{r[0]}-{r[1]}-{r[2]}": ei.shape[1] for r, ei in edges(a).items()})


if __name__ == "__main__":
    main()
