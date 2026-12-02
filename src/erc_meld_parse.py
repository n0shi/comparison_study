"""ERC, our MELD track, step 1: the raw release -> one table of utterances + 16 kHz wavs.

Reads MELD.Raw/{train,dev,test}_sent_emo.csv and the per-utterance mp4 clips
(train_splits, dev_splits_complete, output_repeated_splits_test). Writes
outputs/erc/meld_utterances.csv in the layout of the IEMOCAP table, so the same
feature and training code reads it:

  utt_id      <split>_dia<D>_utt<U>
  session     1-5 = the training dialogues in 5 folds (fixed permutation of the
              training dialogue ids, seed 0), 6 = dev, 7 = test: the folds let
              the text encoder be fine-tuned out of fold, as on IEMOCAP
  split       train / dev / test (the release's split)
  dialog, turn (Utterance_ID), speaker, text, label (the release's emotion),
  seven       the label (neutral joy surprise anger sadness disgust fear)
  soft        one-hot JSON (MELD has no per-annotator votes)
  wav         16 kHz mono wav cut from the clip's audio (PyAV), under --wav_dir
  mp4         the clip

The CSVs hold cp1252 punctuation (’ “ ” …) as C1 control characters; they are
mapped back. A clip that is missing or has no audio gets a 0.1 s silent wav and
is listed (MELD's train set misses dia125_utt3).

Usage:
    python src/erc_meld_parse.py --root /mnt/project/perun2601420/erc_data/meld_raw/MELD.Raw \\
        --wav_dir /mnt/project/perun2601420/erc_data/meld_wav
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout

SEVEN = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
CLIPS = {"train": "train_splits", "dev": "dev_splits_complete", "test": "output_repeated_splits_test"}
SR = 16000
LF = chr(10)


def fix_text(t: str) -> str:
    return "".join(bytes([ord(c)]).decode("cp1252", errors="replace") if 0x80 <= ord(c) <= 0x9F else c
                   for c in str(t)).replace("Â", "").strip()


def to_wav(mp4: Path, out: Path) -> bool:
    """decode the clip's first audio stream to 16 kHz mono float32 wav; False if there is none."""
    import av
    import soundfile as sf
    try:
        with av.open(str(mp4)) as c:
            if not c.streams.audio:
                return False
            rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
            chunks = []
            for frame in c.decode(audio=0):
                for f in rs.resample(frame):
                    chunks.append(f.to_ndarray().reshape(-1))
            for f in rs.resample(None):
                chunks.append(f.to_ndarray().reshape(-1))
    except Exception as e:   # broken clip: reported, silent wav instead
        print(f"  {mp4.name}: {type(e).__name__}: {e}")
        return False
    if not chunks:
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, np.concatenate(chunks).astype(np.float32), SR)
    return True


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MELD.Raw directory")
    ap.add_argument("--wav_dir", required=True)
    ap.add_argument("--out", default="outputs/erc/meld_utterances.csv")
    ap.add_argument("--max_rows", type=int, default=0, help="smoke: only this many rows per split")
    a = ap.parse_args()
    root, wdir = Path(a.root), Path(a.wav_dir)
    parts = []
    for split in ("train", "dev", "test"):
        d = pd.read_csv(root / f"{split}_sent_emo.csv", encoding="utf-8")
        require({"Utterance", "Speaker", "Emotion", "Dialogue_ID", "Utterance_ID"} <= set(d.columns),
                f"{split}_sent_emo.csv columns", found=list(d.columns))
        if a.max_rows:
            d = d.iloc[:a.max_rows]
        d["split"] = split
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    require(set(df.Emotion) <= set(SEVEN), "seven emotions", found=sorted(set(df.Emotion)))
    out = pd.DataFrame({
        "utt_id": df.split + "_dia" + df.Dialogue_ID.astype(str) + "_utt" + df.Utterance_ID.astype(str),
        "split": df.split, "dialog": df.split + "_dia" + df.Dialogue_ID.astype(str),
        "turn": df.Utterance_ID.astype(int), "speaker": df.Speaker.astype(str),
        "text": df.Utterance.map(fix_text), "label": df.Emotion, "seven": df.Emotion})
    require(out.utt_id.is_unique, "unique utterance ids")
    out["soft"] = [json.dumps({e: 1.0}) for e in out.seven]
    tr = np.sort(df[df.split == "train"].Dialogue_ID.unique())
    fold = dict(zip(np.random.default_rng(0).permutation(tr), np.arange(len(tr)) % 5 + 1))
    out["session"] = np.where(out.split == "train", df.Dialogue_ID.map(fold).fillna(0).astype(int),
                              np.where(out.split == "dev", 6, 7))
    wavs, mp4s, missing = [], [], []
    for i, r in enumerate(df.itertuples()):
        mp4 = root / CLIPS[r.split] / f"dia{r.Dialogue_ID}_utt{r.Utterance_ID}.mp4"
        wav = wdir / r.split / f"dia{r.Dialogue_ID}_utt{r.Utterance_ID}.wav"
        if not wav.is_file() and not (mp4.is_file() and to_wav(mp4, wav)):
            import soundfile as sf
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, np.zeros(SR // 10, np.float32), SR)
            missing.append(out.utt_id.iloc[i])
        wavs.append(str(wav))
        mp4s.append(str(mp4) if mp4.is_file() else "")
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(df)} clips", flush=True)
    out["wav"], out["mp4"] = wavs, mp4s
    out = out[["utt_id", "session", "split", "dialog", "turn", "speaker", "text", "label", "seven", "soft", "wav", "mp4"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, lineterminator=LF)
    print(f"{len(out)} utterances, {out.dialog.nunique()} dialogues -> {a.out}")
    print("per split:", out.split.value_counts().to_dict(), " train folds:", out[out.split == "train"].session.value_counts().sort_index().to_dict())
    print(f"no audio (silent wav): {len(missing)} {missing[:10]}")


if __name__ == "__main__":
    main()
