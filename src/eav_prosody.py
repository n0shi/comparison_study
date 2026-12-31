"""EAV: wordless audio features (prosody), one vector per second of each speaking wav.

WavLM hears the words, and the words name the emotion (eav_results.md), so the
audio nodes of the main comparison use only how the voice sounds. Per subject,
sNN_prosody.npy (100, 20, 9) float32, rows = speaking recordings in session
order, columns:

  db_mean, db_std, db_p95   frame level in dBFS (40-ms frames, 10-ms hop)
  active                    share of frames above the recording's quiet level
                            (10th percentile) + 12 dB; 1 - active = pause
  voiced                    share of frames with a clear pitch
  f0_mean, f0_std           log2 pitch of the voiced frames (autocorrelation,
                            70-400 Hz); 0 where the second has none
  centroid_khz              spectral centroid of the active frames
  tilt                      slope of log power over log frequency, 100-5000 Hz,
                            of the active frames (voice effort)

Levels keep the recording's own loudness (WavLM's extractor normalises it away).

Usage (Perun, CPU):
    sbatch cluster/eav_prosody.slurm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from common import require, setup_stdout

SR, WIN, HOP, NFFT = 16000, 640, 160, 2048
NAMES = ["db_mean", "db_std", "db_p95", "active", "voiced", "f0_mean", "f0_std", "centroid_khz", "tilt"]


def prosody(x: np.ndarray) -> np.ndarray:
    """(20, 9) from 20 s of 16-kHz audio."""
    x = np.pad(x[: 20 * SR], (0, max(0, 20 * SR - len(x)) + WIN))
    n = 20 * SR // HOP  # one frame per 10 ms, starting at t = i * HOP
    fr = x[np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]]
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    active = db > np.percentile(db, 10) + 12
    fr = fr - fr.mean(1, keepdims=True)
    # autocorrelation by FFT; pitch = the best lag between 70 and 400 Hz
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, NFFT)) ** 2)[:, :WIN]
    lo, hi = SR // 400, SR // 70
    lag = lo + ac[:, lo:hi].argmax(1)
    voiced = active & (ac[np.arange(n), lag] > 0.4 * (ac[:, 0] + 1e-12))
    f0 = np.log2(SR / lag)
    spec = np.abs(np.fft.rfft(fr * np.hanning(WIN), NFFT)) ** 2
    freq = np.fft.rfftfreq(NFFT, 1 / SR)
    cent = (spec * freq).sum(1) / (spec.sum(1) + 1e-12) / 1000
    band = (freq >= 100) & (freq <= 5000)
    lf = np.log10(freq[band])
    lf = lf - lf.mean()
    tilt = (10 * np.log10(spec[:, band] + 1e-12) @ lf) / (lf ** 2).sum()
    out = np.zeros((20, len(NAMES)), np.float32)
    for s in range(20):
        sl = slice(s * 100, (s + 1) * 100)
        a, v = active[sl], voiced[sl]
        out[s] = [db[sl].mean(), db[sl].std(), np.percentile(db[sl], 95), a.mean(), v.mean(),
                  f0[sl][v].mean() if v.any() else 0.0, f0[sl][v].std() if v.any() else 0.0,
                  cent[sl][a].mean() if a.any() else 0.0, tilt[sl][a].mean() if a.any() else 0.0]
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-42")
    ap.add_argument("--eav", default="/mnt/project/perun2601420/eav_data/EAV")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/features/prosody")
    a = ap.parse_args()
    t = pd.read_csv(a.trials, keep_default_na=False)
    lo, hi = map(int, a.subjects.split("-"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in range(lo, hi + 1):
        d = t[(t.subject == s) & (t.task == "speak")].sort_values("idx")
        require(len(d) == 100, f"subject {s}: 100 speaking recordings", 100, len(d))
        rows = []
        for r in d.itertuples():
            wav, sr = sf.read(str(Path(a.eav) / r.audio), dtype="float32")
            require(sr == 44100, "EAV wavs are 44.1 kHz", 44100, sr)
            rows.append(prosody(resample_poly(wav, 160, 441).astype(np.float32)))
        x = np.stack(rows)
        require(np.isfinite(x).all(), f"subject {s}: finite prosody")
        np.save(out / f"s{s:02d}_prosody.npy", x)
        f0 = x[..., 5][x[..., 5] > 0]
        print(f"subject {s}: {x.shape}, level {x[..., 0].mean():.1f} dB, active {x[..., 3].mean():.2f}, "
              f"voiced {x[..., 4].mean():.2f}, f0 {2 ** np.median(f0):.0f} Hz", flush=True)


if __name__ == "__main__":
    main()
