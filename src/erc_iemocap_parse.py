"""ERC extension, step 1: IEMOCAP_full_release -> one table of utterances.

Reads, per dialogue, dialog/EmoEvaluation/<dialog>.txt (final label, V/A/D,
each evaluator's categories) and dialog/transcriptions/<dialog>.txt (text,
times). One row per evaluated utterance (-> outputs/erc/iemocap_utterances.csv):

  utt_id, session (1-5), dialog, turn (order by start time within the dialogue),
  speaker (e.g. Ses01F = the female actor of session 1), gender, kind (impro /
  script), start, end, text, label (the release's final label: neu hap sad ang
  exc fru sur fea dis oth xxx), six / four (the label if it is one of the
  literature's 6 / 4 classes, else empty), soft (JSON: share of the external
  evaluators' votes per category; an evaluator naming k categories gives each
  1/k), n_eval, self_label (the actor's own evaluation, when present),
  val / act / dom (the release's means), wav / avi (paths, empty if missing).

Literature setups (DialogueRNN onwards; MMGCN, M3Net, GraphSmile):
  6 classes  neu hap sad ang exc fru, 7433 utterances in 151 dialogues
  4 classes  neu hap sad ang (exc dropped, not merged), 4543 utterances
  split      sessions 1-4 train, session 5 test
Utterances with other labels (xxx, sur, fea, dis, oth) stay in the table as
context: the dialogue keeps every turn, only the target is missing.

Only the external evaluators (C-E*) make the soft label; the actors' own
ratings (C-F* / C-M*) are kept apart in self_label.

Usage:
    python src/erc_iemocap_parse.py --root /path/to/IEMOCAP_full_release
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from common import require, setup_stdout

CATS = {"neutral": "neu", "happiness": "hap", "sadness": "sad", "anger": "ang",
        "frustration": "fru", "excited": "exc", "surprise": "sur", "fear": "fea",
        "disgust": "dis", "other": "oth"}
SIX = ["neu", "hap", "sad", "ang", "exc", "fru"]
FOUR = ["neu", "hap", "sad", "ang"]
# DialogueRNN / MMGCN counts of the 6-class setup (all sessions); a mismatch is printed, not fatal
EXPECTED_SIX = {"hap": 648, "sad": 1084, "neu": 1708, "ang": 1103, "exc": 1041, "fru": 1849}

RE_TURN = re.compile(r"^\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\s+(\S+)\s+(\S+)\s+\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]")
RE_CAT = re.compile(r"^C-([EFM])(\d+):\s*(.*)$")
RE_TRANS = re.compile(r"^(\S+)\s+\[(\d+\.\d+)-(\d+\.\d+)\]:\s?(.*)$")


def parse_categories(rest: str) -> list[str]:
    """'Frustration; Anger;\t(comment)' -> ['fru', 'ang']; 'Other:sarcasm;' -> ['oth']."""
    rest = rest.split("(")[0]
    out = []
    for part in rest.split(";"):
        name = part.strip().split(":")[0].strip().lower()
        if name:
            out.append(CATS.get(name, "oth"))
    return out


def parse_eval(path: Path) -> dict:
    turns, cur = {}, None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_TURN.match(line)
        if m:
            s, e, uid, lab, v, a, d = m.groups()
            cur = turns[uid] = dict(start=float(s), end=float(e), label=lab, val=float(v),
                                    act=float(a), dom=float(d), ext=[], self=[])
            continue
        m = RE_CAT.match(line.strip())
        if m and cur is not None:
            who, _, rest = m.groups()
            cats = parse_categories(rest)
            if cats:
                (cur["ext"] if who == "E" else cur["self"]).append(cats)
    return turns


def parse_trans(path: Path) -> dict:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_TRANS.match(line.strip())
        if m:
            out[m.group(1)] = m.group(4).strip()
    return out


def soft_label(ext: list[list[str]]) -> dict:
    c = Counter()
    for cats in ext:
        for x in cats:
            c[x] += 1 / len(cats)
    n = sum(c.values())
    return {k: round(v / n, 4) for k, v in sorted(c.items())} if n else {}


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains Session1 ... Session5 (searched below it)")
    ap.add_argument("--out", default="outputs/erc/iemocap_utterances.csv")
    a = ap.parse_args()

    root = Path(a.root)
    evals = sorted(p for p in root.rglob("EmoEvaluation/*.txt")
                   if not p.name.startswith("._") and p.parent.parent.name == "dialog"
                   and re.match(r"Session[1-5]$", p.parent.parent.parent.name))
    require(len(evals) > 0, "EmoEvaluation files found under --root", expected="Session*/dialog/EmoEvaluation/*.txt",
            found=str(root))
    sessions = sorted({p.parent.parent.parent.name for p in evals})
    print(f"root {root}: {len(evals)} dialogues in {sessions}")

    rows, no_text = [], 0
    for ev in evals:
        dialog = ev.stem
        sess_dir = ev.parent.parent.parent
        session = int(sess_dir.name[-1])
        turns = parse_eval(ev)
        trans = parse_trans(ev.parent.parent / "transcriptions" / f"{dialog}.txt")
        avi = sess_dir / "dialog" / "avi" / "DivX" / f"{dialog}.avi"
        order = sorted(turns, key=lambda u: (turns[u]["start"], u))
        for k, uid in enumerate(order):
            t = turns[uid]
            g = uid.rsplit("_", 1)[1][0]
            require(g in "FM", "turn name ends in F### or M###", found=uid)
            text = trans.get(uid)
            no_text += text is None
            wav = sess_dir / "sentences" / "wav" / dialog / f"{uid}.wav"
            lab = t["label"]
            self_lab = Counter(x for c in t["self"] for x in c).most_common(1)
            rows.append(dict(
                utt_id=uid, session=session, dialog=dialog, turn=k, speaker=f"Ses0{session}{g}", gender=g,
                kind="impro" if "_impro" in dialog else "script", start=t["start"], end=t["end"],
                text=text or "", label=lab, six=lab if lab in SIX else "", four=lab if lab in FOUR else "",
                soft=json.dumps(soft_label(t["ext"])), n_eval=len(t["ext"]),
                self_label=self_lab[0][0] if self_lab else "", val=t["val"], act=t["act"], dom=t["dom"],
                wav=str(wav) if wav.is_file() else "", avi=str(avi) if avi.is_file() else ""))
    df = pd.DataFrame(rows)

    print(f"utterances {len(df)}, dialogues {df.dialog.nunique()}, speakers {df.speaker.nunique()}, "
          f"without transcript {no_text}")
    print("dialogues per session", df.groupby("session").dialog.nunique().to_dict())
    print("impro / script dialogues", df.drop_duplicates("dialog").kind.value_counts().to_dict())
    print("turns per dialogue: median", int(df.groupby("dialog").size().median()),
          "min", int(df.groupby("dialog").size().min()), "max", int(df.groupby("dialog").size().max()))
    print("final labels", df.label.value_counts().to_dict())
    six = df[df.six != ""]
    print(f"6 classes: {len(six)} (literature 7433); train {int((six.session < 5).sum())}, "
          f"test {int((six.session == 5).sum())} (literature 5810 / 1623)")
    got = six.six.value_counts().to_dict()
    for c in SIX:
        flag = "" if got.get(c, 0) == EXPECTED_SIX[c] else "   <- differs"
        print(f"   {c}: {got.get(c, 0)} (expected {EXPECTED_SIX[c]}){flag}")
    four = df[df.four != ""]
    print(f"4 classes: {len(four)} (literature 4543); train {int((four.session < 5).sum())}, "
          f"test {int((four.session == 5).sum())} (literature 3600 / 943)")
    print("external evaluators per utterance", df.n_eval.value_counts().sort_index().to_dict())
    soft_max = df.soft.map(lambda s: max(json.loads(s).values()) if json.loads(s) else 0)
    print(f"soft label: unanimous {float((soft_max == 1).mean()):.3f}, "
          f"median top share {float(soft_max.median()):.2f}")
    agree = six[six.self_label != ""]
    if len(agree):
        print(f"actor's own label == final label: {float((agree.self_label == agree.six).mean()):.3f} "
              f"on {len(agree)} utterances")
    print(f"wav found {int((df.wav != '').sum())} / {len(df)}, avi found {df[df.avi != ''].dialog.nunique()} / "
          f"{df.dialog.nunique()} dialogues")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
