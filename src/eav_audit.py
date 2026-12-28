"""EAV, step 2: measure the raw recordings (no model, no training).

Per subject (--subject N, one array task each) reads every raw file listed in
outputs/eav/eav_trials.csv (eav_parse.py) and writes to outputs/eav/audit/:

  sNN_video.csv   one row per mp4 x 5-s segment (seg 0-3, the release's cut;
                  seg 4 = the tail past 20 s): fps, frames, size, mean
                  brightness, motion (mean |diff| of 160x120 grey frames at
                  5 fps), face found (OpenCV Haar, 5 fps), face width / centre,
                  mouth motion (lower half of the face box)
  sNN_audio.csv   one row per wav x segment: rate, channels, length, peak,
                  RMS dBFS, clipped share, noise floor (10th pct of 25-ms frame
                  dB), loud level (95th pct), SNR (their difference), active
                  share (frames > floor + 12 dB), median f0 of active frames
                  (autocorrelation, 70-400 Hz), spectral centroid
  sNN_eeg.csv     one row per recording x channel: DC, std, peak-to-peak,
                  saturated share (|x| >= 3000), log10 band power (Welch, 2-s
                  windows) delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma
                  30-45, line 48-52 and slow (the 0.5-Hz bin), jump to the previous
                  recording (|first sample - last sample of the one before|)
  sNN_eeg_psd.npz mean log PSD over channels per recording (0-100 Hz, 0.5 Hz)

Then --merge joins them with eav_trials.csv into outputs/eav/audit/all_*.csv
and prints the tables the report needs (by class, task, gender, subject).

Usage (Perun):
    sbatch cluster/eav_audit.slurm           # array 1-42
    python src/eav_audit.py --merge
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
from scipy.signal import welch

from common import require, setup_stdout

CH = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4",
      "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
BANDS = {"slow": (0.25, 1.0), "delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30),
         "gamma": (30, 45), "line": (48, 52)}
SEG = 5.0


def seg_of(t: float) -> int:
    return min(int(t // SEG), 4)


def video_stats(path: Path, cascade) -> list[dict]:
    cap = cv2.VideoCapture(str(path))
    require(cap.isOpened(), f"opens {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    acc = {s: dict(bright=[], motion=[], face=[], fw=[], fx=[], fy=[], mouth=[]) for s in range(5)}
    prev, prev_face, box = None, None, None
    n = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if n % 6 == 0:  # 5 fps, as the release's loader
            ok, frame = cap.retrieve()
            if ok:
                s = seg_of(n / fps)
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(g, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
                a = acc[s]
                a["bright"].append(small.mean())
                if prev is not None:
                    a["motion"].append(np.abs(small - prev).mean())
                prev = small
                faces = cascade.detectMultiScale(cv2.resize(g, (w // 2, h // 2)), 1.1, 5, minSize=(40, 40))
                a["face"].append(len(faces) > 0)
                if len(faces):
                    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3]) * 2
                    box = (x, y, fw, fh)
                    a["fw"].append(fw / w)
                    a["fx"].append((x + fw / 2) / w)
                    a["fy"].append((y + fh / 2) / h)
                if box is not None:
                    x, y, fw, fh = box
                    mouth = cv2.resize(g[y + fh // 2: y + fh, x: x + fw], (48, 24)).astype(np.float32)
                    if prev_face is not None:
                        a["mouth"].append(np.abs(mouth - prev_face).mean())
                    prev_face = mouth
        n += 1
    cap.release()
    rows = []
    for s, a in acc.items():
        if not a["bright"]:
            continue
        m = lambda v: float(np.mean(v)) if v else np.nan
        rows.append(dict(seg=s, fps=fps, frames=n, dur=n / fps, width=w, height=h,
                         bright=m(a["bright"]), motion=m(a["motion"]), face_rate=m(a["face"]),
                         face_w=float(np.median(a["fw"])) if a["fw"] else np.nan,
                         face_x=m(a["fx"]), face_y=m(a["fy"]), mouth_motion=m(a["mouth"])))
    return rows


def f0_track(x: np.ndarray, sr: int, active: np.ndarray, hop: int, win: int) -> float:
    lo, hi = int(sr / 400), int(sr / 70)
    f0 = []
    for i in np.flatnonzero(active)[::2]:
        fr = x[i * hop: i * hop + win]
        if len(fr) < win:
            continue
        fr = fr - fr.mean()
        ac = np.correlate(fr, fr, "full")[win - 1:]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.4:
            f0.append(sr / lag)
    return float(np.median(f0)) if f0 else np.nan


def audio_stats(path: Path) -> list[dict]:
    info = sf.info(str(path))
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    ch = x.shape[1]
    x = x.mean(1)
    win, hop = int(0.025 * sr), int(0.010 * sr)
    nfr = max(1, 1 + (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(nfr)[:, None]
    frames = x[idx]
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    floor, loud = np.percentile(db, 10), np.percentile(db, 95)
    active = db > floor + 12
    t = (np.arange(nfr) * hop + win / 2) / sr
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))
    freqs = np.fft.rfftfreq(win, 1 / sr)
    cent = (spec * freqs).sum(1) / (spec.sum(1) + 1e-12)
    # f0 needs longer frames
    w2, h2 = int(0.040 * sr), int(0.020 * sr)
    n2 = max(1, 1 + (len(x) - w2) // h2)
    act2 = np.interp(np.arange(n2) * h2 + w2 / 2, np.arange(nfr) * hop + win / 2, active.astype(float)) > 0.5
    rows = []
    for s in range(5):
        m = seg_of_arr(t) == s
        if not m.any():
            continue
        m2 = act2 & (seg_of_arr((np.arange(n2) * h2 + w2 / 2) / sr) == s)
        rows.append(dict(seg=s, sr=sr, channels=ch, subtype=info.subtype, dur=len(x) / sr,
                         peak=float(np.abs(x).max()), rms_dbfs=float(10 * np.log10((x ** 2).mean() + 1e-12)),
                         clip=float((np.abs(x) >= 0.99).mean()), dc=float(x.mean()),
                         floor_db=float(floor), loud_db=float(loud), snr_db=float(loud - floor),
                         seg_db=float(np.percentile(db[m], 95)), active=float(active[m].mean()),
                         f0=f0_track(x, sr, m2, h2, w2),
                         centroid=float(np.median(cent[m & active])) if (m & active).any() else np.nan))
    return rows


def seg_of_arr(t: np.ndarray) -> np.ndarray:
    return np.minimum((t // SEG).astype(int), 4)


def eeg_stats(mat: Path, lab: Path, trials: pd.DataFrame) -> tuple[list[dict], np.ndarray, np.ndarray]:
    m = sio.loadmat(str(mat))
    key = "seg1" if "seg1" in m else "seg"
    x = np.asarray(m[key], dtype=np.float64)  # (time, channel, recording)
    require(x.shape == (10000, 30, 200), f"{mat.name}: (10000, 30, 200)", (10000, 30, 200), x.shape)
    y = np.asarray(sio.loadmat(str(lab))["label"])
    require(y.shape == (10, 200), f"{lab.name}: (10, 200)", (10, 200), y.shape)
    lab10 = y.argmax(0) + 1
    exp = trials.sort_values("idx")["class10"].to_numpy()
    agree = float((lab10 == exp).mean())
    f, p = welch(x, fs=500, nperseg=1000, axis=0)  # p: (freq, channel, recording)
    rows = []
    for r in range(200):
        jump = np.abs(x[0, :, r] - x[-1, :, r - 1]) if r else np.full(30, np.nan)
        step = np.abs(np.diff(x[:, :, r], axis=0)).mean(0)
        for c in range(30):
            v = x[:, c, r]
            d = dict(idx=r + 1, ch=CH[c], dc=v.mean(), std=v.std(), ptp=np.ptp(v),
                     sat=float((np.abs(v) >= 3000).mean()), step=step[c], jump=jump[c],
                     label_agrees=bool(lab10[r] == exp[r]))
            for b, (lo, hi) in BANDS.items():
                sel = (f >= lo) & (f < hi)
                d[b] = float(np.log10(p[sel, c, r].mean() + 1e-20))
            rows.append(d)
    keep = f <= 100
    psd = np.log10(p[keep].mean(1).T + 1e-20)  # (recording, freq)
    print(f"  EEG label file agrees with meta order on {agree:.3f} of recordings")
    return rows, psd, f[keep]


def run_subject(s: int, eav: Path, trials: pd.DataFrame, out: Path) -> None:
    t = trials[trials.subject == s]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    require(not cascade.empty(), "Haar cascade loads")
    vr, ar = [], []
    for row in t.itertuples():
        for d in video_stats(eav / row.video, cascade):
            vr.append(dict(subject=s, idx=row.idx, **d))
        if row.audio:
            for d in audio_stats(eav / row.audio):
                ar.append(dict(subject=s, idx=row.idx, **d))
    pd.DataFrame(vr).to_csv(out / f"s{s:02d}_video.csv", index=False)
    pd.DataFrame(ar).to_csv(out / f"s{s:02d}_audio.csv", index=False)
    er, psd, f = eeg_stats(eav / f"subject{s}" / "EEG" / f"subject{s}_eeg.mat",
                           eav / f"subject{s}" / "EEG" / f"subject{s}_eeg_label.mat", t)
    e = pd.DataFrame(er)
    e.insert(0, "subject", s)
    e.to_csv(out / f"s{s:02d}_eeg.csv", index=False)
    np.savez_compressed(out / f"s{s:02d}_eeg_psd.npz", psd=psd.astype(np.float32), f=f)
    print(f"subject {s}: video rows {len(vr)}, audio rows {len(ar)}, eeg rows {len(e)}")


def merge(trials: pd.DataFrame, out: Path) -> None:
    for kind in ("video", "audio", "eeg"):
        parts = sorted(out.glob(f"s[0-9][0-9]_{kind}.csv"))
        require(len(parts) == 42, f"42 per-subject {kind} tables", 42, len(parts))
        d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        d = d.merge(trials[["subject", "idx", "task", "emotion", "iteration", "conv", "turn", "gender", "age",
                            "split_official"]], on=["subject", "idx"], how="left")
        d.to_csv(out / f"all_{kind}.csv", index=False)
        print(f"all_{kind}.csv: {len(d)} rows")
    psd = np.stack([np.load(out / f"s{s:02d}_eeg_psd.npz")["psd"] for s in range(1, 43)])
    np.savez_compressed(out / "all_eeg_psd.npz", psd=psd, f=np.load(out / "s01_eeg_psd.npz")["f"])


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--eav", default="/mnt/project/perun2601420/eav_data/EAV")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/audit")
    a = ap.parse_args()
    trials = pd.read_csv(a.trials, keep_default_na=False, na_values=[""])
    trials["audio"] = trials["audio"].fillna("")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge(trials, out)
    else:
        require(a.subject is not None, "--subject or --merge")
        run_subject(a.subject, Path(a.eav), trials, out)


if __name__ == "__main__":
    main()
