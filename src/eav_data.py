"""EAV: the frozen features as 5-s segments, and the zero point of each subject.

One example = one 5-s segment (4 per recording, as in the release), with
  eeg      (5 s, 30 channels, 5 bands)  DE per second ("eeg_car": average reference)
  face     (5 s, 768)                   face ViT per second
  eeg40    as eeg with gamma 30-40 Hz (the stored sixth band) instead of 30-45
  prosody  (5 s, 9)                     wordless audio per second (speaking only)
  wavlm<L> (5 s, 1024)                  WavLM-large layer L per second (reads the words)
  cbramod  (5 s, 30, 200)               CBraMod per channel and second (the EEG variant)
Segment rows carry subject, idx, seg, emotion, label and the split columns of
eav_splits.csv, so eav_splits.fold() applies to them directly.

zero_point() makes the features relative to the subject: "calib" subtracts the
mean of the subject's four calibration recordings (the scale then comes from the
training rows of each fold, scale()), "subject" z-scores over all the subject's
segments. Both are computed within one subject only.

Usage (self-check, Perun):
    python src/eav_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout
from eav_splits import fold

EMOS = ["neutral", "anger", "happiness", "sadness", "calmness"]
FILES = {"eeg": ("eeg", "de"), "eeg40": ("eeg", "de"), "eeg_car": ("eeg_car", "de"), "face": ("face", "face"), "prosody": ("prosody", "prosody"),
         "cbramod": ("eeg", "cbramod")}


def load(features: str | Path, splits: str | Path, task: str = "speak",
         modalities: tuple[str, ...] = ("eeg", "face", "prosody")) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Segments of one task ('speak' or 'listen'), rows in (subject, idx, seg) order."""
    d = pd.read_csv(splits).sort_values(["subject", "idx"]).reset_index(drop=True)
    speak = (d.task == "speak").to_numpy()
    keep = (d.task == task).to_numpy()
    out = {}
    for name in modalities:
        speech_only = name == "prosody" or name.startswith("wavlm")
        require(not speech_only or task == "speak", f"{name} exists for speaking recordings only")
        folder, stem = ("audio", "wavlm") if name.startswith("wavlm") else FILES[name]
        parts = []
        for s in sorted(d.subject.unique()):
            path = Path(features) / folder / f"s{s:02d}_{stem}.npy"
            if name.startswith("wavlm"):   # (recording, second, layer, 1024): one layer
                x = np.load(path, mmap_mode="r")[:, :, int(name[5:])].astype(np.float32)
            else:
                x = np.load(path).astype(np.float32)
            if name == "cbramod":  # (recording, channel, second, 200) -> seconds first
                x = x.transpose(0, 2, 1, 3)
            rows = keep[(d.subject == s).to_numpy()]
            if speech_only:        # already speaking recordings only, in session order
                require(len(x) == rows.sum(), f"subject {s} {name} rows", int(rows.sum()), len(x))
            else:
                x = x[rows]
            if name.startswith("eeg"):
                x = x[..., [0, 1, 2, 3, 5]] if name == "eeg40" else x[..., :5]  # the sixth band is 30-40 Hz
            parts.append(x.reshape(len(x), 4, 5, *x.shape[2:]).reshape(len(x) * 4, 5, *x.shape[2:]))
        out[name] = np.concatenate(parts)
    meta = segments(d, task)
    for name, x in out.items():
        require(len(x) == len(meta) and np.isfinite(x).all(), f"{name}: one finite row per segment", len(meta), len(x))
    require(speak.sum() == 4200, "4200 speaking recordings", 4200, int(speak.sum()))
    return meta, out


def segments(splits: pd.DataFrame, task: str = "speak") -> pd.DataFrame:
    """The segment rows of one task in (subject, idx, seg) order: what the runs' row numbers point to."""
    rec = splits.sort_values(["subject", "idx"])
    rec = rec[rec.task == task].reset_index(drop=True)
    meta = rec.loc[rec.index.repeat(4)].reset_index(drop=True)
    meta["seg"] = np.tile(np.arange(4), len(rec))
    meta["label"] = meta.emotion.map({e: i for i, e in enumerate(EMOS)})
    return meta


def zero_point(meta: pd.DataFrame, x: np.ndarray, mode: str = "calib") -> np.ndarray:
    """Per subject and per feature (all dims after time): see the module docstring."""
    require(mode in ("calib", "subject"), "zero point mode", "calib | subject", mode)
    out = np.empty_like(x)
    subj, calib = meta.subject.to_numpy(), meta.calib.to_numpy()
    for s in np.unique(subj):
        m = subj == s
        ref = x[m & calib] if mode == "calib" else x[m]
        out[m] = x[m] - ref.mean((0, 1))
        if mode == "subject":
            out[m] /= x[m].std((0, 1)) + 1e-6
    return out


def scale(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Divide by the training rows' standard deviation per feature (all dims after time)."""
    return x / (x[train].std((0, 1)) + 1e-6)


def main() -> None:
    setup_stdout()
    for task, mods, n in (("speak", ("eeg", "face", "prosody"), 16128), ("listen", ("eeg", "face"), 16128)):
        meta, x = load("outputs/eav/features", "outputs/eav/eav_splits.csv", task, mods)
        used = ~meta.calib.to_numpy()
        require(used.sum() == n, f"{task}: segments without calibration", n, int(used.sum()))
        print(task, "segments", len(meta), "without calibration", int(used.sum()),
              {k: v.shape[1:] for k, v in x.items()})
        for name, v in x.items():
            z = zero_point(meta, v)
            c = meta.calib.to_numpy() & (meta.subject == 1).to_numpy()
            require(np.abs(z[c].mean((0, 1))).max() < 1e-2, f"{name}: calibration mean is zero after centring")
            f = fold(meta, 0, 0)
            y = scale(z, f["train"])
            require(np.isfinite(y).all(), f"{name}: finite after scaling")
            print(f"  {name}: fold (0,0) train {f['train'].sum()} val {f['val'].sum()} test {f['test'].sum()}, "
                  f"|train| mean {np.abs(y[f['train']]).mean():.2f}")


if __name__ == "__main__":
    main()
