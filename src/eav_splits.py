"""EAV, step 4: scripted dialogues and the folds of the main protocol.

Each emotion has 10 scripted dialogues of 4 turns and each subject plays 5 of
them; the neutral line is the same for everyone and fixed by the iteration. The
dialogue of a conversation is found by clustering the four turns' Whisper text.

Main protocol, "new subjects and new dialogues": 6 subject groups (gender
stratified, as eav_probes.py) x 5 dialogue groups (2 dialogues per emotion;
neutral by iteration) = 30 folds. Fold (i, j) tests subjects i on dialogue
group j, selects epochs on subjects i+1 and dialogue group j+1, and trains on
the other subjects and the other 3 dialogue groups, so no subject and no line is
in two parts.

Calibration: each subject's neutral speaking recordings of iterations 1-4 give
the zero point of that subject's features; they are never trained on or scored.
Listening recordings get their subject and dialogue group the same way (the
actor's side of the same conversation).

Writes outputs/eav/eav_splits.csv, one row per recording (8400): subject, idx,
task, emotion, iteration, dialogue (0-9, -1 for neutral), dgroup (0-4), sgroup
(0-5), calib (True = calibration recording).

Usage:
    python src/eav_splits.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.feature_extraction.text import TfidfVectorizer

from common import require, setup_stdout

EMOTIONAL = ["anger", "happiness", "sadness", "calmness"]
CALIB_ITERATIONS = 4


def dialogues(t: pd.DataFrame, text: dict) -> pd.Series:
    """Dialogue id per (subject, emotion, conversation) of the emotional recordings."""
    out = pd.Series(-1, index=t.index)
    sp = t.task == "speak"
    for emo in EMOTIONAL:
        d = t[sp & (t.emotion == emo)]
        d = d.assign(text=[text[(r.subject, r.idx)].lower() for r in d.itertuples()])
        docs = d.sort_values(["subject", "conv", "turn"]).groupby(["subject", "conv"]).text.apply(" ".join)
        X = TfidfVectorizer(sublinear_tf=True).fit_transform(docs.values).toarray()
        lab = fcluster(linkage(pdist(X, "cosine"), "average"), 10, criterion="maxclust") - 1
        D = 1 - X @ X.T
        same = np.equal.outer(lab, lab) & ~np.eye(len(lab), dtype=bool)
        require(len(set(lab)) == 10 and D[same].mean() < 0.3, f"{emo}: 10 clean dialogue clusters",
                "10 clusters, mean within distance < 0.3", (len(set(lab)), round(float(D[same].mean()), 2)))
        docs = pd.Series(lab, index=docs.index)
        require(not docs.reset_index().duplicated(["subject", 0]).any(), f"{emo}: a subject plays a dialogue once")
        m = t.emotion == emo  # listening recordings of the same conversation too
        out[m] = [int(docs[(r.subject, r.conv)]) for r in t[m].itertuples()]
    return out


def dialogue_groups(t: pd.DataFrame) -> pd.Series:
    """Five groups with 2 dialogues per emotion, balanced by how often each was played."""
    out = pd.Series(-1, index=t.index)
    for emo in EMOTIONAL:
        m = t.emotion == emo
        size = t[m & (t.task == "speak")].drop_duplicates(["subject", "conv"]).dialogue.value_counts()
        order = sorted(range(10), key=lambda d: (-size[d], d))
        group = {d: g for d, g in zip(order, [0, 1, 2, 3, 4, 4, 3, 2, 1, 0])}
        out[m] = t[m].dialogue.map(group)
    m = t.emotion == "neutral"
    out[m] = (t[m].iteration - 1) % 5
    return out


def subject_groups(t: pd.DataFrame) -> pd.Series:
    g = t.drop_duplicates("subject").set_index("subject").gender
    order = list(g[g == "female"].index) + list(g[g == "male"].index)
    return t.subject.map({s: i % 6 for i, s in enumerate(order)})


def fold(splits: pd.DataFrame, i: int, j: int, protocol: str = "main") -> dict[str, np.ndarray]:
    """Boolean masks train / val / test of fold (i, j); calibration rows are in none.
    protocol "p2" (new subjects only, dialogues shared): test = subject group i, j unused."""
    s, d = splits.sgroup.to_numpy(), splits.dgroup.to_numpy()
    use = ~splits.calib.to_numpy()
    vi, vj = (i + 1) % 6, (j + 1) % 5
    if protocol == "p2":
        return {"test": use & (s == i), "val": use & (s == vi), "train": use & (s != i) & (s != vi)}
    return {"test": use & (s == i) & (d == j), "val": use & (s == vi) & (d == vj),
            "train": use & (s != i) & (s != vi) & (d != j) & (d != vj)}


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="outputs/eav/asr/eav_asr.jsonl")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/eav_splits.csv")
    a = ap.parse_args()
    text = {(r["subject"], r["idx"]): r["text"] for r in map(json.loads, open(a.asr, encoding="utf-8"))}
    t = pd.read_csv(a.trials, keep_default_na=False).sort_values(["subject", "idx"]).reset_index(drop=True)
    t["dialogue"] = dialogues(t, text)
    t["dgroup"] = dialogue_groups(t)
    t["sgroup"] = subject_groups(t)
    t["calib"] = (t.emotion == "neutral") & (t.iteration <= CALIB_ITERATIONS)
    out = t[["subject", "idx", "task", "emotion", "iteration", "dialogue", "dgroup", "sgroup", "calib"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)

    sp = out[out.task == "speak"].reset_index(drop=True)
    tested = np.zeros(len(sp), int)
    sizes = []
    for i in range(6):
        for j in range(5):
            f = fold(sp, i, j)
            require(not (f["train"] & f["val"]).any() and not (f["train"] & f["test"]).any(), "disjoint parts")
            tr, te = sp[f["train"]], sp[f["test"]]
            require(not set(tr.subject) & set(te.subject), "no subject in train and test")
            key = lambda x: set(zip(x.emotion, np.where(x.emotion == "neutral", x.iteration, x.dialogue)))
            require(not key(tr) & key(te) and not key(tr) & key(sp[f["val"]]), "no line in two parts")
            tested += f["test"]
            sizes.append({k: int(v.sum()) for k, v in f.items()})
    require((tested == (~sp.calib).astype(int)).all(), "every scored recording tested exactly once")
    print(f"wrote {a.out} ({len(out)} rows)")
    print("speaking recordings per part, over the 30 folds:\n", pd.DataFrame(sizes).describe().loc[["min", "mean", "max"]].round(0))
    print("speaking recordings per dialogue group and emotion:\n", sp[~sp.calib].groupby(["dgroup", "emotion"]).size().unstack())


if __name__ == "__main__":
    main()
