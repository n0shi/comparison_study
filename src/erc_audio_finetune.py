"""ERC, our own IEMOCAP track: WavLM-large fine-tuned on the emotion labels,
out of fold by session (the audio counterpart of erc_text_finetune.py).

  --held k (1-4)  fine-tune on the other sessions of 1-4, encode session k
  --held 5        fine-tune on sessions 1-4, encode session 5 (the test set)

Input: the utterance wavs of the official release (the table's `wav` column),
16 kHz mono. Training takes a random crop of at most --crop_s seconds;
encoding takes the first 20 s. The CNN feature encoder stays frozen; the
transformer and a linear head on the masked mean of the last layer are
trained with cross-entropy on the setup's labelled utterances (AdamW, lr
3e-5, warm-up 10 %, batch 8, 4 epochs, gradient checkpointing). The epoch is
chosen on weighted F1 of 10 % of the training dialogues. Features: the masked
mean of the last layer of the chosen epoch (1024), for every utterance of the
held session, labelled or not.

Output: outputs/erc/ft_wavlm/feat_s<k>.h5 and s<k>.json (for k = 1-4 also the
held session's weighted F1, an out-of-fold probe); --merge writes
outputs/erc/feat_wavlmft.h5 in the table's row order (erc_train.py --audio
wavlmft).

Usage (GPU node; HF_HOME with microsoft/wavlm-large cached, HF_HUB_OFFLINE=1):
    python src/erc_audio_finetune.py --held 1        # ... --held 5
    python src/erc_audio_finetune.py --merge
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import require, setup_stdout

CLASSES = {"six": ["neu", "hap", "sad", "ang", "exc", "fru"], "four": ["neu", "hap", "sad", "ang"]}
SR = 16000
ENC_S = 20.0
LF = chr(10)


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32")
    require(sr == SR, "16 kHz wavs", expected=SR, found=(path, sr))
    return wav.mean(1) if wav.ndim == 2 else wav


def merge(a) -> None:
    df = pd.read_csv(a.utts, keep_default_na=False)
    parts = {}
    for k in range(1, 6):
        p = Path(a.out_dir) / f"feat_s{k}.h5"
        require(p.is_file(), f"{p} exists (run --held {k} first)")
        with h5py.File(p, "r") as h:
            for u, x in zip((s.decode() for s in h["utt_id"][:]), h["x"][:]):
                parts[u] = x
    missing, extra = sorted(set(df.utt_id) - set(parts)), sorted(set(parts) - set(df.utt_id))
    require(not missing and not extra, "the five sessions cover the table exactly",
            found=dict(missing=(len(missing), missing[:3]), extra=(len(extra), extra[:3])))
    x = np.stack([parts[u] for u in df.utt_id])
    out = Path(a.feat_dir) / "feat_wavlmft.h5"
    with h5py.File(out, "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
        h.attrs["model"] = "microsoft/wavlm-large fine-tuned out of fold by session (erc_audio_finetune.py)"
    print(f"{x.shape} -> {out}")


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances_official.csv")
    ap.add_argument("--setup", default="six", choices=list(CLASSES))
    ap.add_argument("--held", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--model", default="microsoft/wavlm-large")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop_s", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=0, help="smoke: use only this many training utterances")
    ap.add_argument("--out_dir", default="outputs/erc/ft_wavlm")
    ap.add_argument("--feat_dir", default="outputs/erc")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    require(a.held is not None, "--held or --merge")

    import torch
    from torch import nn
    from transformers import AutoFeatureExtractor, WavLMModel, get_linear_schedule_with_warmup
    require(torch.cuda.is_available(), "a GPU")
    device = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    cls = CLASSES[a.setup]
    df = pd.read_csv(a.utts, keep_default_na=False)
    df["y"] = df[a.setup].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
    require((df.wav != "").all(), "every utterance has its wav")
    fit_sessions = [s for s in (1, 2, 3, 4) if s != a.held]
    pool = df[df.session.isin(fit_sessions)]
    dialogs = pool.dialog.unique()
    val_d = set(rng.permutation(dialogs)[:max(2, int(round(0.1 * len(dialogs))))])
    tr = pool[~pool.dialog.isin(val_d) & (pool.y >= 0)]
    va = pool[pool.dialog.isin(val_d) & (pool.y >= 0)]
    if a.max_train:
        tr, va = tr.iloc[:a.max_train], va.iloc[:max(16, a.max_train // 4)]
    held = df[df.session == a.held]
    print(f"held session {a.held}: fine-tune on sessions {fit_sessions} ({len(tr)} utterances, "
          f"{len(va)} for the epoch), encode {len(held)} utterances", flush=True)

    fe = AutoFeatureExtractor.from_pretrained(a.model)
    enc = WavLMModel.from_pretrained(a.model)
    enc.freeze_feature_encoder()
    enc.gradient_checkpointing_enable()

    class Clf(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.drop = enc, nn.Dropout(0.1)
            self.head = nn.Linear(enc.config.hidden_size, len(cls))

        def forward(self, wavs):
            b = fe(wavs, sampling_rate=SR, padding=True, return_attention_mask=True, return_tensors="pt").to(device)
            h = self.enc(b["input_values"], attention_mask=b["attention_mask"]).last_hidden_state
            m = self.enc._get_feature_vector_attention_mask(h.shape[1], b["attention_mask"]).unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return v, self.head(self.drop(v))

    model = Clf().to(device)

    def encode(paths, bs=8):
        feats, probs = [], []
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(paths), bs):
                wavs = []
                for p in paths[i:i + bs]:
                    w = load_wav(p)[: int(ENC_S * SR)]
                    wavs.append(np.pad(w, (0, max(0, SR // 10 - len(w)))))
                v, logits = model(wavs)
                feats.append(v.float().cpu().numpy())
                probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(feats), np.concatenate(probs)

    def crop(w):
        n = int(a.crop_s * SR)
        if len(w) > n:
            s = int(rng.integers(0, len(w) - n + 1))
            w = w[s:s + n]
        return np.pad(w, (0, max(0, SR // 10 - len(w))))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(tr) / a.batch))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    paths, ys = tr.wav.tolist(), tr.y.to_numpy()
    best, best_state, hist = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(paths))
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model([crop(load_wav(paths[j])) for j in idx])
            loss = nn.functional.cross_entropy(logits.float(), torch.as_tensor(ys[idx], device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        _, pv = encode(va.wav.tolist())
        f = float(f1_score(va.y, pv.argmax(1), average="weighted"))
        hist.append(dict(epoch=ep, valid_wF1=f))
        print(f"epoch {ep}: inner-valid wF1 {f:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if f > best:
            best = f
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    x, p = encode(held.wav.tolist())
    info = dict(held=a.held, fit_sessions=fit_sessions, model=a.model, setup=a.setup, lr=a.lr, batch=a.batch,
                epochs=a.epochs, crop_s=a.crop_s, seed=a.seed, history=hist,
                chosen=int(np.argmax([h["valid_wF1"] for h in hist]) + 1))
    if a.held != 5:   # session 5 is the test set: its labels are not read here
        lab = held.y.to_numpy() >= 0
        info["held_wF1"] = float(f1_score(held.y[lab], p[lab].argmax(1), average="weighted"))
        print(f"held session {a.held}: classifier wF1 {info['held_wF1']:.4f} (out of fold)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    require(np.isfinite(x).all(), "finite features")
    with h5py.File(out / f"feat_s{a.held}.h5", "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(held.utt_id.tolist(), dtype="S"))
    (out / f"s{a.held}.json").write_text(json.dumps(info, indent=1) + LF, encoding="utf-8")
    print(f"-> {out}/feat_s{a.held}.h5 {x.shape}")


if __name__ == "__main__":
    main()
