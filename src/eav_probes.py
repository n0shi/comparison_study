"""EAV, step 3: what the audit's simple numbers already tell (no deep model).

Reads outputs/eav/audit/all_{video,audio,eeg}.csv (eav_audit.py --merge) and
outputs/eav/eav_trials.csv; writes outputs/eav/audit/report_*.csv and prints:

  quality     per subject: EEG channels with std > 3x the subject's median or
              < 1 uV, saturated share, mean jump between recordings; audio SNR,
              clipped share, speech share per 5-s segment; video face rate
  gender      means by gender x task x emotion (f0, loudness, speech share,
              motion, mouth motion, face size, EEG band powers)
  emg         EEG beta/gamma (13-45 Hz) speaking minus listening, per emotion
              and channel group: how much of "speaking EEG" is muscle
  ratings     questionnaire: self vs experimenter, by emotion and gender
  probes      logistic regression on the 20-s means of the audit's numbers,
              speaking recordings, 5 classes, three protocols:
                official   per subject, the release's split (first 14 / last 6
                           recordings of each class)
                block      per subject, leave one conversation block out: the
                           20 iterations fall into 12 blocks of adjacent
                           same-emotion iterations (1-2, 3-4, 5-6, 7, 8, 9,
                           10-11, 12-13, 14-15, 16-17, 18-19, 20); each fold
                           holds out one block per emotion plus the neutral
                           recordings of those iterations; every emotion has 3
                           blocks, so 3 folds, and they come out as three
                           stretches of the session (iterations 1-7, 8-13, 14-20)
                subject    leave 7 subjects out (6 folds, gender-stratified),
                           features z-scored per subject
              feature sets: time (the recording's position only), video, audio,
              eeg (30 ch x 6 bands), eeg_base (minus the same iteration's
              neutral listening recording), all.

Usage:
    python src/eav_probes.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import require, setup_stdout

EMOS = ["neutral", "anger", "happiness", "sadness", "calmness"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma", "line"]
VID = ["bright", "motion", "face_rate", "face_w", "face_x", "face_y", "mouth_motion"]
AUD = ["rms_dbfs", "peak", "snr_db", "floor_db", "loud_db", "active", "f0", "centroid"]
GROUPS = {"frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
          "temporal": ["T7", "T8", "FC5", "FC6", "CP5", "CP6"],
          "central": ["FC1", "FC2", "C3", "Cz", "C4", "CP1", "CP2"],
          "parietal": ["P7", "P3", "Pz", "P4", "P8"],
          "occipital": ["PO9", "O1", "Oz", "O2", "PO10"]}
BLOCKS = [[1, 2], [3, 4], [5, 6], [7], [8], [9], [10, 11], [12, 13], [14, 15], [16, 17], [18, 19], [20]]


def block_folds(trials: pd.DataFrame) -> pd.Series:
    """Fold id per recording: fold k holds out the k-th block of every emotion."""
    it_emo = trials.drop_duplicates("iteration").set_index("iteration")["iter_emotion"]
    per_emo = {}
    for b in BLOCKS:
        per_emo.setdefault(it_emo[b[0]], []).append(b)
    n = min(len(v) for v in per_emo.values())  # anger has 3 blocks (1-2, 8, 14-15) etc.
    fold_of_it = {}
    for emo, bl in per_emo.items():
        for k, b in enumerate(bl):
            for it in b:
                fold_of_it[it] = k % n
    return trials["iteration"].map(fold_of_it)


def features(out: Path, trials: pd.DataFrame) -> pd.DataFrame:
    v = pd.read_csv(out / "all_video.csv")
    a = pd.read_csv(out / "all_audio.csv")
    e = pd.read_csv(out / "all_eeg.csv")
    v = v[v.seg < 4].groupby(["subject", "idx"])[VID].mean().add_prefix("v_")
    a = a[a.seg < 4].groupby(["subject", "idx"])[AUD].mean().add_prefix("a_")
    ew = e.pivot_table(index=["subject", "idx"], columns="ch", values=BANDS)
    ew.columns = [f"e_{b}_{c}" for b, c in ew.columns]
    f = trials.set_index(["subject", "idx"]).join([v, a, ew])
    return f.reset_index()


def probe(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, knn: bool = False) -> np.ndarray:
    m = KNeighborsClassifier(1) if knn else make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    Xtr = np.nan_to_num(X[train]); Xte = np.nan_to_num(X[test])
    m.fit(Xtr, y[train])
    return m.predict(Xte)


def run_probes(f: pd.DataFrame, sets: dict[str, list[str]]) -> pd.DataFrame:
    sp = f[f.task == "speak"].reset_index(drop=True)
    y = sp["emotion"].map({e: i for i, e in enumerate(EMOS)}).to_numpy()
    sp["fold_block"] = block_folds(sp)
    subj = np.sort(sp.subject.unique())
    # gender-stratified subject folds
    g = sp.drop_duplicates("subject").set_index("subject")["gender"]
    order = list(g[g == "female"].index) + list(g[g == "male"].index)
    sfold = {s: i % 6 for i, s in enumerate(order)}
    sp["fold_subj"] = sp.subject.map(sfold)
    rows = []
    for name, cols in sets.items():
        X = sp[cols].to_numpy(dtype=float)
        knn = name == "time"
        # official and block: per subject
        for proto in ("official", "block"):
            pred = np.full(len(sp), -1)
            for s in subj:
                ms = (sp.subject == s).to_numpy()
                if proto == "official":
                    tr = ms & (sp.split_official == "train").to_numpy()
                    te = ms & (sp.split_official == "test").to_numpy()
                    pred[te] = probe(X, y, tr, te, knn)
                else:
                    for k in sorted(sp.fold_block.unique()):
                        te = ms & (sp.fold_block == k).to_numpy()
                        tr = ms & ~te
                        pred[te] = probe(X, y, tr, te, knn)
            rows += score(sp, y, pred, name, proto)
        # subject-independent: z-score each subject's features over its own recordings
        Xz = sp[cols].copy()
        Xz = Xz.groupby(sp.subject).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)) if name != "time" else Xz
        Xz = Xz.to_numpy(dtype=float)
        pred = np.full(len(sp), -1)
        for k in range(6):
            te = (sp.fold_subj == k).to_numpy()
            pred[te] = probe(Xz, y, ~te, te, knn)
        rows += score(sp, y, pred, name, "subject")
    return pd.DataFrame(rows)


def score(sp, y, pred, name, proto):
    m = pred >= 0
    out = [dict(features=name, protocol=proto, group="all", n=int(m.sum()),
                acc=accuracy_score(y[m], pred[m]), f1=f1_score(y[m], pred[m], average="macro"))]
    for gname in ("female", "male"):
        mg = m & (sp.gender == gname).to_numpy()
        out.append(dict(features=name, protocol=proto, group=gname, n=int(mg.sum()),
                        acc=accuracy_score(y[mg], pred[mg]), f1=f1_score(y[mg], pred[mg], average="macro")))
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/eav/audit")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    a = ap.parse_args()
    out = Path(a.out)
    trials = pd.read_csv(a.trials)
    pd.set_option("display.width", 200)

    # quality per subject
    e = pd.read_csv(out / "all_eeg.csv")
    med = e.groupby("subject")["std"].transform("median")
    e["bad"] = (e["std"] > 3 * med) | (e["std"] < 1)
    chq = e.groupby(["subject", "ch"])["bad"].mean().reset_index()
    q_eeg = e.groupby("subject").agg(std_med=("std", "median"), sat=("sat", "mean"), jump=("jump", "median"),
                                     step=("step", "median"))
    q_eeg["bad_channels"] = chq[chq.bad > 0.5].groupby("subject")["ch"].apply(lambda c: " ".join(c))
    q_eeg["n_bad"] = chq[chq.bad > 0.5].groupby("subject").size()
    au = pd.read_csv(out / "all_audio.csv")
    q_aud = au[au.seg == 0].groupby("subject").agg(snr=("snr_db", "median"), rms=("rms_dbfs", "median"),
                                                 clip=("clip", "mean"), dur=("dur", "median"))
    q_aud = q_aud.join(au[au.seg < 4].pivot_table(index="subject", columns="seg", values="active").add_prefix("speech_seg"))
    vi = pd.read_csv(out / "all_video.csv")
    q_vid = vi.groupby("subject").agg(face_rate=("face_rate", "mean"), face_w=("face_w", "median"),
                                      bright=("bright", "median"), frames=("frames", "median"))
    q = q_eeg.join(q_aud).join(q_vid).join(trials.drop_duplicates("subject").set_index("subject")[["gender", "age"]])
    q.to_csv(out / "report_quality.csv")
    print("== quality per subject\n", q.round(3).to_string())

    # EEG band power and EMG: speaking minus listening
    e["group"] = e.ch.map({c: g for g, cs in GROUPS.items() for c in cs})
    emg = e.groupby(["subject", "task", "emotion", "group"])[["alpha", "beta", "gamma", "line"]].mean().reset_index()
    sp = emg[emg.task == "speak"].set_index(["subject", "emotion", "group"])
    ls = emg[emg.task == "listen"].set_index(["subject", "emotion", "group"])
    d = (sp[["alpha", "beta", "gamma"]] - ls[["alpha", "beta", "gamma"]]).reset_index()
    d.to_csv(out / "report_emg.csv", index=False)
    print("\n== EEG log10 power, speaking minus listening (mean over subjects)\n",
          d.groupby(["emotion", "group"])[["alpha", "beta", "gamma"]].mean().unstack().round(3).to_string())
    print("\n== EEG log10 gamma by task x emotion (all channels)\n",
          e.groupby(["task", "emotion"])["gamma"].mean().unstack().round(3).to_string())

    # gender tables
    f = features(out, trials)
    cols = ["v_motion", "v_mouth_motion", "v_face_w", "a_f0", "a_rms_dbfs", "a_active", "a_snr_db", "a_centroid"]
    gm = f.groupby(["gender", "task", "emotion"])[cols].mean()
    gm.to_csv(out / "report_gender.csv")
    print("\n== by gender x task x emotion\n", gm.round(3).to_string())
    eg = e.groupby(["gender", "task"])[["delta", "theta", "alpha", "beta", "gamma"]].mean()
    print("\n== EEG band log-power by gender x task\n", eg.round(3).to_string())

    # questionnaire
    qq = pd.read_csv(Path(a.trials).with_name("eav_questionnaire.csv")).merge(
        trials.drop_duplicates("subject")[["subject", "gender"]], on="subject")
    rt = qq.groupby(["emotion", "rater"])[["level", "arousal"]].agg(["mean", "std"]).round(2)
    print("\n== questionnaire (level = the sheet's 'level of Emotion', -5..5)\n", rt.to_string())
    pv = qq.pivot_table(index=["subject", "emotion", "conv"], columns="rater", values=["level", "arousal"])
    agree = {v: pv[v].dropna().corr().loc["self", "exp"] for v in ("level", "arousal")}
    print("self vs experimenter correlation:", {k: round(x, 3) for k, x in agree.items()})
    print(qq.groupby(["gender", "emotion", "rater"])[["level", "arousal"]].mean().unstack().round(2).to_string())
    rt.to_csv(out / "report_questionnaire.csv")

    # probes
    sets = {"time": ["idx"],
            "video": [f"v_{c}" for c in VID],
            "audio": [f"a_{c}" for c in AUD],
            "eeg": [c for c in f.columns if c.startswith("e_")]}
    # baseline: subtract the same iteration's neutral *listening* recording (a speaking
    # baseline would make the neutral class exactly zero)
    base = f[(f.task == "listen") & (f.emotion == "neutral")].set_index(["subject", "iteration"])[sets["eeg"]]
    fb = f.set_index(["subject", "iteration"])
    eb = (fb[sets["eeg"]] - base.reindex(fb.index).to_numpy()).add_suffix("_b")
    f = pd.concat([fb.reset_index(), eb.reset_index(drop=True)], axis=1)
    sets["eeg_base"] = list(eb.columns)
    sets["all"] = sets["video"] + sets["audio"] + sets["eeg"]
    r = run_probes(f, sets)
    r.to_csv(out / "report_probes.csv", index=False)
    print("\n== probes, speaking recordings, 5 classes (chance 0.20)\n",
          r.pivot_table(index="features", columns=["protocol", "group"], values="acc").round(3).to_string())


if __name__ == "__main__":
    main()
