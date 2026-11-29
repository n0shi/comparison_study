"""ERC extension: the literature's pre-extracted features as an utterance table.

The feature track of MMGCN / M3Net / GraphSmile (files from M3Net's Dropbox,
identical to MMGCN's repo), read with erc_lit_inspect.SafeUnpickler:

  IEMOCAP_features.pkl          ids, speakers (M/F), labels, GloVe text (100),
                                openSMILE audio (1582), visual (342), sentences,
                                train ids (120), test ids (31)
  iemocap_features_roberta.pkl  speakers, labels, RoBERTa layers 1-4 (1024 each),
                                sentences, train (108), test (31), valid (12)
  MELD_features_raw1.pkl        utterance numbers, speakers (one-hot 9), labels,
                                text (600), audio (300), visual (342), sentences,
                                train+valid (1152), test (280), None
  meld_features_roberta.pkl     speakers, emotion, sentiment, RoBERTa 1-4,
                                sentences, train (1038), test (280), valid (114)

The text RoBERTa was fine-tuned on the emotion labels of the training split
(COSMIC): only the given train / valid / test split is leak-free with it.

load(dataset, lit_dir, text) -> (table, feats, classes): one row per
utterance in dialogue order (columns utt_id, dialog, turn, speaker, y, soft,
split, session) and {"t", "a", "v"} arrays in the same row order. Every
utterance of these files is labelled (the files keep only the 6 / 7 classes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import require
from erc_lit_inspect import safe_load

# label index -> name (DialogueRNN / COSMIC order); checked against the counts in load()
LIT_CLASSES = {"iemocap": ["hap", "sad", "neu", "ang", "exc", "fru"],
               "meld": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]}
# test-split counts the order must reproduce (MELD README; IEMOCAP: DialogueRNN's 6-class test set)
EXPECTED_TEST = {"meld": {"neutral": 1256, "joy": 402, "surprise": 281, "anger": 345, "sadness": 208,
                          "fear": 50, "disgust": 68},
                 "iemocap": {"hap": 144, "sad": 245, "neu": 384, "ang": 170, "exc": 299, "fru": 381}}


def _text(rob: list, idx0: int, d, how: str) -> np.ndarray:
    layers = [np.asarray(rob[idx0 + k][d], dtype=np.float32) for k in range(4)]
    return layers[0] if how == "r1" else np.mean(layers, 0)


def load(dataset: str, lit_dir: str | Path, text: str = "r1", utts_csv: str | Path | None = None):
    lit = Path(lit_dir)
    rows, T, A, V = [], [], [], []
    if dataset == "iemocap":
        base = safe_load(lit / "IEMOCAP_features.pkl")
        rob = safe_load(lit / "iemocap_features_roberta.pkl")
        ids, spk, lab, _, aud, vis, sent, tr_all, te = base
        _, lab_r, *_r, sent_r, tr, te_r, va = rob
        require(set(tr) | set(va) == set(tr_all) and set(te_r) == set(te), "the two IEMOCAP files share the split",
                found=(len(tr), len(va), len(tr_all), len(te)))
        split = {**{d: "train" for d in tr}, **{d: "valid" for d in va}, **{d: "test" for d in te}}
        for d in sorted(ids):
            require(list(lab[d]) == list(lab_r[d]) and list(sent[d]) == list(sent_r[d]),
                    f"{d}: labels and sentences agree between the two files")
            t = _text(rob, 2, d, text)
            for k, u in enumerate(ids[d]):
                rows.append(dict(utt_id=u, dialog=d, turn=k, speaker=f"{d[:5]}{spk[d][k]}", y=int(lab[d][k]),
                                 split=split[d], session=int(d[4])))
            T.append(t)
            A.append(np.asarray(aud[d], dtype=np.float32))
            V.append(np.asarray(vis[d], dtype=np.float32))
    elif dataset == "meld":
        base = safe_load(lit / "MELD_features_raw1.pkl")
        rob = safe_load(lit / "meld_features_roberta.pkl")
        ids, _, lab, _, aud, vis, *_ = base
        spk_r, lab_r, _, *_r, sent_r, tr, te, va = rob
        split = {**{d: "train" for d in tr}, **{d: "valid" for d in va}, **{d: "test" for d in te}}
        for d in sorted(split):
            require(list(lab[d]) == list(lab_r[d]), f"MELD dialogue {d}: labels agree between the two files")
            t = _text(rob, 3, d, text)
            for k, u in enumerate(ids[d]):
                rows.append(dict(utt_id=f"{d}_{u}", dialog=str(d), turn=k,
                                 speaker=f"{d}_{int(np.argmax(spk_r[d][k]))}", y=int(lab[d][k]),
                                 split=split[d], session=-1))
            T.append(t)
            A.append(np.asarray(aud[d], dtype=np.float32))
            V.append(np.asarray(vis[d], dtype=np.float32))
    else:
        raise ValueError(dataset)
    df = pd.DataFrame(rows)
    feats = {"t": np.concatenate(T), "a": np.concatenate(A), "v": np.concatenate(V)}
    require(all(len(x) == len(df) for x in feats.values()), "one feature row per utterance",
            found={k: len(x) for k, x in feats.items()})
    cls = LIT_CLASSES[dataset]

    # the label order is only known by convention: check it on the test counts
    got = df[df.split == "test"].y.map(dict(enumerate(cls))).value_counts().to_dict()
    for c, n in EXPECTED_TEST[dataset].items():
        print(f"   test {c}: {got.get(c, 0)} (expected {n})" + ("" if got.get(c, 0) == n else "   <- differs"))

    df["soft"] = "{}"
    if dataset == "iemocap" and utts_csv and Path(utts_csv).is_file():
        ours = pd.read_csv(utts_csv, keep_default_na=False).set_index("utt_id")
        hit = df.utt_id.isin(ours.index)
        df.loc[hit, "soft"] = ours.loc[df.utt_id[hit], "soft"].to_numpy()
        # agreement of the literature's labels with the release's final labels
        same = (df[hit].y.map(dict(enumerate(cls))).to_numpy() == ours.loc[df.utt_id[hit], "label"].to_numpy())
        print(f"   matched to our table: {int(hit.sum())} / {len(df)}; same label as the release: "
              f"{float(same.mean()):.4f} ({int((~same).sum())} differ)")
        diff = df[hit][~same]
        if len(diff):
            pairs = pd.Series(list(zip(ours.loc[diff.utt_id, "label"], diff.y.map(dict(enumerate(cls))))))
            print("   release -> literature:", pairs.value_counts().head(8).to_dict())
        # do the soft labels' classes still exist? keep only the setup's classes
        df["soft"] = [json.dumps({c: v for c, v in json.loads(s).items() if c in cls}) for s in df.soft]
    return df, feats, cls
