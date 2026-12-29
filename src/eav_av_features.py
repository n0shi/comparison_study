"""EAV: frozen audio and face features per subject, one vector per second.

  --modality audio   sNN_wavlm.npy (100, 20, 25, 1024) float16: WavLM-large
                     (microsoft/wavlm-large), every hidden layer (0 = CNN
                     output), mean over the frames of each second; the speaking
                     wav (44.1 kHz) is resampled to 16 kHz and cut to 20 s, the
                     whole 20 s pass through the model at once. Rows follow the
                     speaking recordings in session order.
  --modality face    sNN_face.npy (200, 20, 768) float16 and sNN_face_logits.npy
                     (200, 20, 7) float32: trpakov/vit-face-expression on the
                     largest OpenCV face (box widened by 20 %) at 5 fps, CLS of
                     the last layer and the 7 expression logits, mean per second;
                     sNN_face_found.npy (200, 20) share of frames with a face (a
                     second without a face keeps the last box). All 200
                     recordings (listening too).

Usage (Perun, GPU):
    sbatch cluster/eav_av_features.slurm        # MOD=audio or MOD=face
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout

SR = 16000


def audio(rows: pd.DataFrame, eav: Path, device: str) -> np.ndarray:
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, WavLMModel
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-large")
    model = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device).eval()
    out = np.zeros((len(rows), 20, model.config.num_hidden_layers + 1, model.config.hidden_size), np.float16)
    with torch.no_grad():
        for i, r in enumerate(rows.itertuples()):
            wav, sr = sf.read(str(eav / r.audio), dtype="float32")
            require(sr == 44100, "EAV wavs are 44.1 kHz", 44100, sr)
            wav = resample_poly(wav, 160, 441).astype(np.float32)[: 20 * SR]
            wav = np.pad(wav, (0, 20 * SR - len(wav)))
            b = fe(wav, sampling_rate=SR, return_tensors="pt").to(device)
            hs = torch.stack(model(**b, output_hidden_states=True).hidden_states)[:, 0]  # (25, T, 1024)
            T = hs.shape[1]
            edges = np.linspace(0, T, 21).round().astype(int)
            for k in range(20):
                out[i, k] = hs[:, edges[k]:edges[k + 1]].mean(1).cpu().numpy()
    return out


def face(rows: pd.DataFrame, eav: Path, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    name = "trpakov/vit-face-expression"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name).to(device).eval()
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    emb = np.zeros((len(rows), 20, model.config.hidden_size), np.float16)
    logit = np.zeros((len(rows), 20, model.config.num_labels), np.float32)
    found = np.zeros((len(rows), 20), np.float32)
    for i, r in enumerate(rows.itertuples()):
        cap = cv2.VideoCapture(str(eav / r.video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        crops, secs, hit, box, n = [], [], [], None, 0
        while True:
            if not cap.grab():
                break
            t = n / fps
            if n % 6 == 0 and t < 20:
                ok, fr = cap.retrieve()
                if ok:
                    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                    f = cascade.detectMultiScale(cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2)), 1.1, 5, minSize=(40, 40))
                    if len(f):
                        x, y, w, h = max(f, key=lambda b: b[2] * b[3]) * 2
                        box = (x, y, w, h)
                    hit.append(len(f) > 0)
                    if box is None:
                        x, y, w, h = fr.shape[1] // 4, fr.shape[0] // 8, fr.shape[1] // 2, fr.shape[0] // 2
                    else:
                        x, y, w, h = box
                    pad = int(0.2 * w)
                    crop = fr[max(0, y - pad): y + h + pad, max(0, x - pad): x + w + pad]
                    crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    secs.append(int(t))
            n += 1
        cap.release()
        require(len(crops) >= 90, f"{r.video}: frames at 5 fps over 20 s", ">= 90", len(crops))
        with torch.no_grad():
            o = model(**proc(images=crops, return_tensors="pt").to(device), output_hidden_states=True)
        cls = o.hidden_states[-1][:, 0].float().cpu().numpy()
        lg = o.logits.float().cpu().numpy()
        secs, hit = np.array(secs), np.array(hit, float)
        for k in range(20):
            m = secs == k
            if m.any():
                emb[i, k], logit[i, k], found[i, k] = cls[m].mean(0), lg[m].mean(0), hit[m].mean()
    return emb, logit, found


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["audio", "face"], required=True)
    ap.add_argument("--subjects", default="1-42")
    ap.add_argument("--eav", default="/mnt/project/perun2601420/eav_data/EAV")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/features")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = pd.read_csv(a.trials, keep_default_na=False)
    lo, hi = map(int, a.subjects.split("-"))
    out = Path(a.out) / a.modality
    out.mkdir(parents=True, exist_ok=True)
    for s in range(lo, hi + 1):
        d = t[t.subject == s].sort_values("idx")
        if a.modality == "audio":
            d = d[d.task == "speak"]
            require(len(d) == 100, f"subject {s}: 100 speaking recordings", 100, len(d))
            x = audio(d, Path(a.eav), device)
            np.save(out / f"s{s:02d}_wavlm.npy", x)
            print(f"subject {s}: wavlm {x.shape}", flush=True)
        else:
            require(len(d) == 200, f"subject {s}: 200 recordings", 200, len(d))
            e, lg, fd = face(d, Path(a.eav), device)
            np.save(out / f"s{s:02d}_face.npy", e)
            np.save(out / f"s{s:02d}_face_logits.npy", lg)
            np.save(out / f"s{s:02d}_face_found.npy", fd)
            print(f"subject {s}: face {e.shape}, face found {fd.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
