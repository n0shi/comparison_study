"""EAV, step 1: the raw release -> one table of the 8400 recordings.

Reads the release's own tables (subjects.csv, meta_data.csv, questionnaire.xlsx)
and the file list of EAV/subjectN/{Video,Audio,EEG}; writes
outputs/eav/eav_trials.csv, one row per recording:

  subject (1-42), gender, age, idx (1-200, the 3-digit prefix of the file name =
  order in the session), iteration (1-20, ten recordings each), pair (1-5 inside
  the iteration: 1 = the neutral pair), task (listen / speak), emotion (neutral
  anger happiness sadness calmness), iter_emotion (the emotion of the iteration),
  conv (1-5: the k-th iteration of that emotion = the questionnaire's
  "conversation"), turn (1-4: the interaction inside that conversation; 0 for
  neutral), class10 (meta_data's 1-10), video / audio (paths relative to the
  EAV folder; audio only when speaking), self_level / self_arousal /
  exp_level / exp_arousal (questionnaire, -5..5, per conversation; empty for
  neutral and where the sheet has '-'), split_official (train / test: the
  release's per-class first 56 / last 24 five-second segments = first 14 /
  last 6 recordings of each class, in session order).

The release's loaders take the order from os.listdir, which Linux does not sort;
here the order is the 3-digit prefix, checked against meta_data.csv.

Usage:
    python src/eav_parse.py --root /mnt/project/perun2601420/eav_data
"""
from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

from common import require, setup_stdout

EMO = {"Neutral": "neutral", "Anger": "anger", "Happiness": "happiness",
       "Sadness": "sadness", "Calmness": "calmness"}
# meta_data.csv columns 1-10
CLASS10 = ["neutral/listen", "neutral/speak", "sadness/listen", "sadness/speak",
           "anger/listen", "anger/speak", "happiness/listen", "happiness/speak",
           "calmness/listen", "calmness/speak"]
SEQ = list("AACCSSHACHHSSAACCHHS")  # README: the iteration sequence
SEQ_EMO = {"A": "anger", "C": "calmness", "S": "sadness", "H": "happiness"}
Q_EMO = {"happy": "happiness", "calm": "calmness", "sad": "sadness", "anger": "anger",
         "angry": "anger", "sadness": "sadness", "happiness": "happiness", "calmness": "calmness"}
RE_FILE = re.compile(r"^(\d{3})_Trial_(\d{2})_(Listening|Speaking)_([A-Za-z]+?)(_[Aa]ud)?\.(mp4|wav)$")  # some wavs end in _Aud
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_xlsx(path: Path) -> dict[str, dict[str, str]]:
    """Every sheet as {cell ref: text}; no openpyxl needed."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for s in wb.find("m:sheets", NS):
        rid = s.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        part = "xl/" + target[rid].lstrip("/").removeprefix("xl/")
        cells = {}
        for c in ET.fromstring(z.read(part)).iter(f"{{{NS['m']}}}c"):
            v = c.find("m:v", NS)
            if v is None:
                t = c.find("m:is", NS)
                txt = "".join(x.text or "" for x in t.iter(f"{{{NS['m']}}}t")) if t is not None else ""
            else:
                txt = shared[int(v.text)] if c.get("t") == "s" else v.text
            cells[c.get("r")] = (txt or "").strip()
        out[s.get("name")] = cells
    return out


def parse_questionnaire(path: Path) -> pd.DataFrame:
    """One row per subject x emotion x conversation x rater (subject / experimenter)."""
    rows = []
    for name, cells in read_xlsx(path).items():
        m = re.search(r"(\d+)", name)
        require(m is not None, f"questionnaire sheet name with a subject number: {name}")
        subj = int(m.group(1))
        by_row: dict[int, dict[str, str]] = {}
        for ref, txt in cells.items():
            col, r = re.match(r"([A-Z]+)(\d+)", ref).groups()
            by_row.setdefault(int(r), {})[col] = txt
        cur = {}
        for r in sorted(by_row):
            row = by_row[r]
            for col, rater in (("A", "self"), ("E", "exp")):
                txt = row.get(col, "")
                hm = re.search(r"Emotion class:\s*([A-Za-z]+)", txt)
                if hm:
                    key = hm.group(1).lower()
                    require(key in Q_EMO, f"known questionnaire emotion in {name}", list(Q_EMO), key)
                    cur[rater] = Q_EMO[key]
                    continue
                if rater in cur and txt.isdigit() and 1 <= int(txt) <= 5:
                    c1, c2 = (("B", "C") if col == "A" else ("F", "G"))
                    lv, ar = row.get(c1, ""), row.get(c2, "")
                    num = lambda x: float(x) if re.fullmatch(r"-?\d+(\.\d+)?", x) else None
                    rows.append(dict(subject=subj, emotion=cur[rater], conv=int(txt), rater=rater,
                                     level=num(lv), arousal=num(ar)))
    q = pd.DataFrame(rows)
    require(len(q) > 0, "questionnaire rows parsed")
    return q


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding EAV/ and raw/")
    ap.add_argument("--out", default="outputs/eav/eav_trials.csv")
    a = ap.parse_args()
    root = Path(a.root)
    eav = root / "EAV"

    subj = pd.read_csv(root / "raw" / "subjects.csv", skiprows=1)
    subj.columns = [c.strip().lower() for c in subj.columns]
    subj = subj.rename(columns={"index": "subject"})[["subject", "age", "gender"]]
    require(len(subj) == 42, "42 subjects in subjects.csv", 42, len(subj))

    meta = pd.read_csv(root / "raw" / "meta_data.csv", header=None, skiprows=2)
    meta_cls = meta.iloc[:, 5:15].astype(int).to_numpy()
    require(meta_cls.shape == (200, 10) and (meta_cls.sum(1) == 1).all(),
            "meta_data.csv: 200 rows, one-hot over 10 classes", (200, 10), meta_cls.shape)
    meta_class10 = meta_cls.argmax(1) + 1
    meta_name = meta.iloc[:, 18].astype(str).tolist()

    q = parse_questionnaire(root / "raw" / "questionnaire.xlsx")
    qp = q.pivot_table(index=["subject", "emotion", "conv"], columns="rater",
                       values=["level", "arousal"], aggfunc="first")
    qp.columns = [f"{r}_{v}" for v, r in qp.columns]
    qp = qp.reset_index()

    rows = []
    for s in range(1, 43):
        sd = eav / f"subject{s}"
        require(sd.is_dir(), f"folder {sd}")
        vids = sorted((sd / "Video").glob("*.mp4"))
        auds = {int(p.name[:3]): p for p in (sd / "Audio").glob("*.wav")}
        require(len(vids) == 200, f"subject {s}: 200 videos", 200, len(vids))
        require(len(auds) == 100, f"subject {s}: 100 wavs", 100, len(auds))
        conv_seen = {e: 0 for e in SEQ_EMO.values()}
        for v in vids:
            m = RE_FILE.match(v.name)
            require(m is not None, f"video name pattern: {v.name}")
            idx, _, task, emo = int(m.group(1)), m.group(2), m.group(3), EMO[m.group(4)]
            task = "listen" if task == "Listening" else "speak"
            c10 = CLASS10.index(f"{emo}/{task}") + 1
            require(c10 == meta_class10[idx - 1], f"subject {s} idx {idx}: class agrees with meta_data.csv",
                    meta_class10[idx - 1], c10)
            require(meta_name[idx - 1].startswith(f"{idx:03d}_"), f"meta_data.csv row {idx} name", idx, meta_name[idx - 1])
            it = (idx - 1) // 10 + 1
            pair = ((idx - 1) % 10) // 2 + 1
            iter_emo = SEQ_EMO[SEQ[it - 1]]
            require(emo in ("neutral", iter_emo), f"subject {s} idx {idx}: emotion {emo} inside a {iter_emo} iteration")
            require((emo == "neutral") == (pair == 1), f"subject {s} idx {idx}: neutral is the first pair", 1, pair)
            if idx % 10 == 1:
                conv_seen[iter_emo] += 1
            aud = ""
            if task == "speak":
                require(idx in auds, f"subject {s} idx {idx}: speaking recording has a wav")
                am = RE_FILE.match(auds[idx].name)
                require(am is not None and EMO[am.group(4)] == emo, f"wav name matches the video: {auds[idx].name}")
                aud = str(auds[idx].relative_to(eav)).replace("\\", "/")
            rows.append(dict(subject=s, idx=idx, iteration=it, pair=pair, task=task, emotion=emo,
                             iter_emotion=iter_emo, conv=conv_seen[iter_emo],
                             turn=0 if emo == "neutral" else pair - 1, class10=c10,
                             video=str(v.relative_to(eav)).replace("\\", "/"), audio=aud))
    t = pd.DataFrame(rows).merge(subj, on="subject", how="left")
    # the questionnaire rates each emotional conversation; neutral recordings get none
    t = t.merge(qp, on=["subject", "emotion", "conv"], how="left")
    # official split: per subject x class (speaking), first 14 recordings train, last 6 test
    t["split_official"] = ""
    sp = t["task"] == "speak"
    rank = t[sp].groupby(["subject", "emotion"])["idx"].rank(method="first")
    t.loc[sp, "split_official"] = (rank <= 14).map({True: "train", False: "test"})
    require(len(t) == 8400, "8400 recordings", 8400, len(t))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    q.to_csv(out.with_name("eav_questionnaire.csv"), index=False)
    print(f"wrote {out} ({len(t)} rows); questionnaire rows {len(q)}")
    print(t.groupby(["task", "emotion"]).size().unstack())
    print("gender:", subj["gender"].value_counts().to_dict(), " age:", subj["age"].describe().round(1).to_dict())
    print("questionnaire missing per rater:", q.groupby("rater")[["level", "arousal"]].apply(lambda d: d.isna().sum()).to_dict())


if __name__ == "__main__":
    main()
