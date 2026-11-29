"""ERC extension, step 2: frozen features per IEMOCAP utterance.

Rows follow outputs/erc/iemocap_utterances.csv (erc_iemocap_parse.py); every
stage writes outputs/erc/feat_<stage>.h5 with `utt_id` (same order as the CSV)
and `x`:

  e5       intfloat/multilingual-e5-large, the EXIST recipe (s06_features.py):
           "query: " prefix, mean over real tokens, L2-normalised       (N, 1024)
  roberta  roberta-large, frozen: mean over real tokens of each of the last
           4 layers, then their mean (the literature fine-tunes it; this is
           the frozen counterpart, like e5)                             (N, 1024)
  wavlm    microsoft/wavlm-large on the utterance wav (16 kHz): mean over time
           of every hidden layer (0 = CNN output ... 24), so the probe can
           pick the layer                                               (N, 25, 1024)

float16 on disk. A stage that already has its file is skipped (--force redoes it).

Usage (GPU node):
    python src/erc_iemocap_features.py --stages e5 roberta wavlm
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import require, setup_stdout

MODELS = {"e5": "intfloat/multilingual-e5-large", "roberta": "roberta-large", "wavlm": "microsoft/wavlm-large"}
SR = 16000
MAX_S = 30.0          # longest IEMOCAP utterance is ~35 s; the rest is cut


def text_stage(name: str, texts: list[str], device: str, bs: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModel.from_pretrained(MODELS[name], torch_dtype=torch.float16).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            batch = [t if t.strip() else "." for t in texts[i:i + bs]]
            if name == "e5":
                batch = [f"query: {t}" for t in batch]
            b = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            o = model(**b, output_hidden_states=(name == "roberta"))
            m = b["attention_mask"].unsqueeze(-1).to(torch.float32)
            if name == "e5":
                v = (o.last_hidden_state.float() * m).sum(1) / m.sum(1)
                v = torch.nn.functional.normalize(v, dim=-1)
            else:
                hs = o.hidden_states[-4:]
                v = torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs]).mean(0)
            out.append(v.cpu().numpy())
    return np.concatenate(out)


def wavlm_stage(paths: list[str], device: str) -> np.ndarray:
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    fe = AutoFeatureExtractor.from_pretrained(MODELS["wavlm"])
    model = WavLMModel.from_pretrained(MODELS["wavlm"]).to(device).eval()
    out = np.zeros((len(paths), model.config.num_hidden_layers + 1, model.config.hidden_size), np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i, p in enumerate(paths):
            wav, sr = sf.read(p, dtype="float32")
            require(sr == SR, "IEMOCAP sentence wavs are 16 kHz", expected=SR, found=(p, sr))
            wav = wav.mean(1) if wav.ndim == 2 else wav
            wav = wav[: int(MAX_S * SR)]
            if len(wav) < SR // 10:
                wav = np.pad(wav, (0, SR // 10 - len(wav)))
            b = fe(wav, sampling_rate=SR, return_tensors="pt").to(device)
            o = model(**b, output_hidden_states=True)
            out[i] = torch.stack([h[0].mean(0) for h in o.hidden_states]).cpu().numpy()
            if (i + 1) % 1000 == 0 or i + 1 == len(paths):
                print(f"  wavlm {i + 1}/{len(paths)} ({time.time() - t0:.0f} s)", flush=True)
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--out_dir", default="outputs/erc")
    ap.add_argument("--stages", nargs="+", default=["e5", "roberta", "wavlm"], choices=list(MODELS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.utts, keep_default_na=False)
    require(df.utt_id.is_unique, "utt_id unique in the utterance table")
    print(f"{len(df)} utterances, device {device}")
    for st in a.stages:
        path = Path(a.out_dir) / f"feat_{st}.h5"
        if path.is_file() and not a.force:
            print(f"{st}: {path} exists, skipped")
            continue
        t0 = time.time()
        if st == "wavlm":
            require((df.wav != "").all(), "every utterance has its wav", found=int((df.wav == "").sum()))
            x = wavlm_stage(df.wav.tolist(), device)
        else:
            x = text_stage(st, df.text.tolist(), device)
        require(len(x) == len(df) and np.isfinite(x.astype(np.float32)).all(),
                f"{st}: one finite vector per utterance", expected=len(df), found=len(x))
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as h:
            h.create_dataset("x", data=x.astype(np.float16))
            h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
            h.attrs["model"] = MODELS[st]
        print(f"{st}: {x.shape} -> {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
