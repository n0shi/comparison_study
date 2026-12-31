"""EAV: frozen EEG features, per subject, for all 200 recordings (speaking and listening).

Every filter runs on one recording at a time (the release's loader filters the
200 recordings glued together, which carries filter state across them).

  sNN_de.npy       (200, 20, 30, 6) float32: differential entropy
                   0.5 * log(2*pi*e*var) of the zero-phase band-passed signal
                   (4th-order Butterworth) in 1-s windows; bands delta 1-4,
                   theta 4-8, alpha 8-13, beta 13-30, gamma 30-45, gamma40 30-40
                   Hz (the last for the 1-40 Hz control)
  sNN_cbramod.npy  (200, 30, 20, 200) float16: CBraMod (Wang et al., ICLR 2025)
                   encoder output per channel and 1-s patch, frozen; input as in
                   its pretraining: 200 Hz, 0.3-75 Hz band-pass, divided by 100
                   (the release already has the 50 Hz notch)

--reference average re-references every sample to the mean of the 30 channels
before filtering (the release is referenced to the mastoids, next to the jaw
and neck muscles); used with --no_cbramod into its own folder, as the variant
compared on the inner validation.

Order of recordings = the session order (idx 1-200), as in eav_trials.csv.
CBraMod's code is the authors' repository in ext/CBraMod (not copied here);
weights from the Hugging Face repo weighting666/CBraMod.

Usage (Perun, GPU for CBraMod):
    sbatch cluster/eav_eeg_features.slurm
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import require, setup_stdout

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45),
         "gamma40": (30, 40)}
FS = 500


def load(eav: Path, s: int) -> np.ndarray:
    m = sio.loadmat(str(eav / f"subject{s}" / "EEG" / f"subject{s}_eeg.mat"))
    x = np.asarray(m["seg1" if "seg1" in m else "seg"], dtype=np.float64)
    require(x.shape == (10000, 30, 200), f"subject {s} EEG shape", (10000, 30, 200), x.shape)
    return np.transpose(x, (2, 1, 0))  # (recording, channel, time)


def de_features(x: np.ndarray) -> np.ndarray:
    out = np.zeros((x.shape[0], 20, 30, len(BANDS)), np.float32)
    for b, (lo, hi) in enumerate(BANDS.values()):
        sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
        f = sosfiltfilt(sos, x, axis=-1)  # per recording: the time axis only
        var = f.reshape(x.shape[0], 30, 20, FS).var(-1)  # (rec, ch, sec)
        out[..., b] = np.transpose(0.5 * np.log(2 * np.pi * np.e * var + 1e-12), (0, 2, 1))
    return out


def cbramod_features(x: np.ndarray, model, device) -> np.ndarray:
    import torch
    sos = butter(4, [0.3, 75], btype="bandpass", fs=200, output="sos")
    y = resample_poly(x, 2, 5, axis=-1)            # 500 -> 200 Hz, (rec, ch, 4000)
    y = sosfiltfilt(sos, y, axis=-1) / 100.0
    y = y.reshape(x.shape[0], 30, 20, 200).astype(np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(y), 20):
            out.append(model(torch.from_numpy(y[i:i + 20]).to(device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--eav", default="/mnt/project/perun2601420/eav_data/EAV")
    ap.add_argument("--cbramod_dir", default="/mnt/project/perun2601420/ext/CBraMod")
    ap.add_argument("--weights", default="/mnt/home/rupyke723/.cache/huggingface/hub/models--weighting666--CBraMod/"
                    "snapshots/500543c7e30bda1b22bfd51a49301b238dee21fd/pretrained_weights.pth")
    ap.add_argument("--out", default="outputs/eav/features/eeg")
    ap.add_argument("--subjects", default="1-42")
    ap.add_argument("--no_cbramod", action="store_true")
    ap.add_argument("--reference", choices=["mastoid", "average"], default="mastoid")
    a = ap.parse_args()
    lo, hi = map(int, a.subjects.split("-"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = device = None
    if not a.no_cbramod:
        import torch
        import torch.nn as nn
        sys.path.insert(0, a.cbramod_dir)
        from models.cbramod import CBraMod
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CBraMod().to(device)
        model.load_state_dict(torch.load(a.weights, map_location=device))
        model.proj_out = nn.Identity()
        model.eval()
    for s in range(lo, hi + 1):
        x = load(Path(a.eav), s)
        if a.reference == "average":
            x = x - x.mean(axis=1, keepdims=True)  # (recording, channel, time)
        de = de_features(x)
        require(np.isfinite(de).all(), f"subject {s}: finite DE")
        np.save(out / f"s{s:02d}_de.npy", de)
        msg = f"subject {s}: DE {de.shape} mean {de.mean():.2f}"
        if model is not None:
            cb = cbramod_features(x, model, device)
            require(np.isfinite(cb.astype(np.float32)).all(), f"subject {s}: finite CBraMod output")
            np.save(out / f"s{s:02d}_cbramod.npy", cb)
            msg += f", CBraMod {cb.shape} std {cb.astype(np.float32).std():.3f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
