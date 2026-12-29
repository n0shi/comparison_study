"""EAV text control: how much of the label do the spoken words give away?

Reads outputs/eav/asr/eav_asr.jsonl (eav_asr.py) and outputs/eav/eav_trials.csv;
writes outputs/eav/text/{scripts.csv, recordings.csv, probes.csv} and prints:

  quality   empty transcripts, Whisper confidence, words per recording
  scripts   transcripts grouped into scripts (TF-IDF word 1-2 grams, cosine,
            average-linkage clustering at distance 0.6): how many distinct
            lines per emotion, how many subjects read each, whether a line
            ever appears under two emotions
  probes    text -> emotion, TF-IDF + logistic regression and TF-IDF 1-NN, on
            recordings (20 s) and on 5-s segments (words whose start falls in
            the segment), under the three protocols of eav_results.md (official
            split, three session stretches, new subjects in 6 gender-stratified
            folds)

Usage:
    python src/eav_text.py
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from common import require, setup_stdout
from eav_probes import block_folds

EMOS = ["neutral", "anger", "happiness", "sadness", "calmness"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


def scripts(rec: pd.DataFrame) -> pd.DataFrame:
    """Cluster each emotion's transcripts into lines; returns rec with a 'line' id."""
    rec = rec.copy()
    rec["line"] = ""
    for emo in EMOS:
        m = (rec.emotion == emo) & (rec.clean.str.len() > 0)
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(rec.loc[m, "clean"])
        Z = linkage(pdist(X.toarray(), "cosine"), "average")
        lab = fcluster(Z, t=0.6, criterion="distance")
        rec.loc[m, "line"] = [f"{emo[:3]}{k:03d}" for k in lab]
    return rec


def protocol_folds(df: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    out = {"official": [], "block": [], "subject": []}
    for s in sorted(df.subject.unique()):
        ms = (df.subject == s).to_numpy()
        out["official"].append((ms & (df.split_official == "train").to_numpy(),
                                ms & (df.split_official == "test").to_numpy()))
    fb = block_folds(df)
    for s in sorted(df.subject.unique()):
        ms = (df.subject == s).to_numpy()
        for k in sorted(fb.unique()):
            te = ms & (fb == k).to_numpy()
            out["block"].append((ms & ~te, te))
    g = df.drop_duplicates("subject").set_index("subject")["gender"]
    order = list(g[g == "female"].index) + list(g[g == "male"].index)
    fold = df.subject.map({s: i % 6 for i, s in enumerate(order)}).to_numpy()
    for k in range(6):
        out["subject"].append((fold != k, fold == k))
    return out


def run(df: pd.DataFrame, unit: str) -> list[dict]:
    y = df.emotion.map({e: i for i, e in enumerate(EMOS)}).to_numpy()
    rows = []
    for proto, folds in protocol_folds(df).items():
        for model in ("logreg", "1nn"):
            pred = np.full(len(df), -1)
            for tr, te in folds:
                if not te.any():
                    continue
                vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
                Xtr = vec.fit_transform(df.clean[tr]); Xte = vec.transform(df.clean[te])
                clf = LogisticRegression(C=10, max_iter=3000) if model == "logreg" else \
                    KNeighborsClassifier(1, metric="cosine")
                clf.fit(Xtr, y[tr])
                pred[te] = clf.predict(Xte)
            m = pred >= 0
            for grp, mg in (("all", m), ("female", m & (df.gender == "female").to_numpy()),
                            ("male", m & (df.gender == "male").to_numpy())):
                rows.append(dict(unit=unit, protocol=proto, model=model, group=grp, n=int(mg.sum()),
                                 acc=accuracy_score(y[mg], pred[mg]),
                                 f1=f1_score(y[mg], pred[mg], average="macro")))
    return rows


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default="outputs/eav/asr/eav_asr.jsonl")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/text")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    asr = [json.loads(l) for l in open(a.asr, encoding="utf-8")]
    require(len(asr) == 4200, "4200 transcripts", 4200, len(asr))
    t = pd.read_csv(a.trials, keep_default_na=False)
    rec = pd.DataFrame([{k: r[k] for k in ("subject", "idx", "text", "avg_logprob", "no_speech_prob")}
                        | {"n_words": len(r["words"])} for r in asr])
    rec = rec.merge(t[["subject", "idx", "emotion", "iteration", "conv", "turn", "gender", "split_official",
                       "iter_emotion"]], on=["subject", "idx"])
    rec["clean"] = rec.text.map(norm)

    print("== quality")
    print("empty transcripts:", int((rec.clean == "").sum()), "| words per recording:",
          rec.n_words.describe().round(1).to_dict())
    print("avg_logprob:", rec.avg_logprob.describe().round(3).to_dict())
    print(rec.groupby("emotion")[["n_words", "avg_logprob"]].mean().round(2).to_string())
    print(rec.groupby("gender")[["n_words", "avg_logprob"]].mean().round(2).to_string())

    rec = scripts(rec)
    rec.drop(columns=["clean"]).to_csv(out / "recordings.csv", index=False)
    ls = rec[rec.line != ""].groupby(["emotion", "line"]).agg(n=("subject", "size"), subjects=("subject", "nunique"),
                                                             turns=("turn", lambda x: sorted(set(x))),
                                                             example=("text", "first")).reset_index()
    ls.to_csv(out / "scripts.csv", index=False)
    print("\n== scripts (lines) per emotion")
    print(ls.groupby("emotion").agg(lines=("line", "size"), median_subjects=("subjects", "median"),
                                    max_subjects=("subjects", "max"),
                                    lines_read_by_5plus=("subjects", lambda s: int((s >= 5).sum()))).to_string())
    # how often is the line of a recording also read by another subject?
    shared = rec[rec.line != ""].groupby("line").subject.transform("nunique") > 1
    print("recordings whose line is read by at least one other subject:", round(float(shared.mean()), 3))
    print("largest lines:\n", ls.sort_values("subjects", ascending=False).head(12)[["emotion", "subjects", "turns", "example"]]
          .assign(example=lambda d: d.example.str[:90]).to_string(index=False))

    # segments: words whose start is in [5k, 5k+5)
    seg_rows = []
    for r in asr:
        for k in range(4):
            w = [x["w"] for x in r["words"] if 5 * k <= x["s"] < 5 * k + 5]
            seg_rows.append(dict(subject=r["subject"], idx=r["idx"], seg=k, clean=norm("".join(w))))
    seg = pd.DataFrame(seg_rows).merge(rec.drop(columns=["clean", "text"]), on=["subject", "idx"])
    print("\nsegments with no word:", round(float((seg.clean == "").mean()), 3))
    res = pd.DataFrame(run(rec, "recording") + run(seg, "segment"))
    res.to_csv(out / "probes.csv", index=False)
    print("\n== text -> emotion (chance 0.20)\n",
          res[res.group == "all"].pivot_table(index=["unit", "model"], columns="protocol", values="acc").round(3).to_string())
    print(res[(res.group != "all") & (res.model == "logreg")].pivot_table(index=["unit", "group"], columns="protocol",
                                                                        values="acc").round(3).to_string())


if __name__ == "__main__":
    main()
