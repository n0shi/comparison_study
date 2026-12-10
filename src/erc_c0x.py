"""ERC, IEMOCAP: C0x = the part-1 (EXIST) cross-attention model moved to IEMOCAP.

Part 1's model (vlm_quad, the paper's C0) fuses token streams with one fusion
layer: self-attention per stream, then cross-attention with the stream as query
and the other streams as keys and values; the text stream is pooled by its CLS
token, the others by masked mean; a 3-layer MLP head. Here it classifies one
utterance at a time (no dialogue context, like C1). Its blocks (FusionLayer,
EMAModel) are imported from the part-1 code (--part1-root), not copied.

Streams (--mods):
  t  the utterance transcript through XLM-R-large (part 1's transcript stream)
  v  16 frames of the speaker's half through VideoMAE-base with its attention
     biases loaded (videomae_fix.py, as for C0 in this study), pooled to 8
     temporal tokens (part 1's video stream, one clip per utterance)
  a  WavLM-large layer 17 tokens (erc_c0x_inputs.py), projected to the fusion
     width with a position and a type embedding: the one added stream (part 1
     had no audio; on IEMOCAP audio carries 4-8 points)
Part 1's VLM description and physiology streams do not exist in IEMOCAP.

Recipe: part 1's quad run for task 3.1 (configs/c0/task3_1.json), unchanged:
fusion width 512, 8 heads, dropout 0.3, modality dropout 0.15, batch 4 with
gradient accumulation 2, AdamW with layer-wise decay 0.9 (lr 5e-6 text and
video, 5e-5 head, weight decay 0.02), linear warm-up 10 %, 2 epochs with the
backbones frozen, then the text embeddings and layers 0-17 and the video
embeddings and layers 0-5 stay frozen, up to 30 epochs, EMA 0.999, the loss on
the annotators' soft labels with label smoothing 0.05, Dirichlet perturbation
(alpha 25) and inverse-frequency class weights; early stopping on the
validation loss (patience 6, min delta 0.001), and the epoch with the lowest
validation loss is kept (as C0 in this study). Soft labels: the annotators'
votes over the six classes, renormalised (the hard label where none fall in
the six).

Splits: --test trains on sessions 1-4 and predicts session 5 (the test set,
run once); --held k (1-4) trains on the other sessions of 1-4 and predicts
session k. Validation: 10 % of the training dialogues, drawn with the seed.

Output: runs/erc/iemocap_c0x_<mods>_six[_test]/C0x/seed<s>.csv (utt_id,
session, y, p_*, fold: the labelled utterances of the predicted session, the
format of erc_train.py), seed<s>.json (epoch history) and, with --save_emb,
emb_seed<s>.h5 (the pooled fused vector of every utterance of that session).

MELD (--dataset meld; erc_results.md, "C4, C0x on MELD and the contextual text
on IEMOCAP: plan"): seven classes, one-hot targets (MELD has no votes), the
inputs of erc_c0x_inputs.py --dataset meld. --test trains on the training split
(sessions 1-5) and predicts the test split (session 7; the dev split, session 6,
is predicted too: seed<s>_dev.csv and, with --save_emb, its vectors); --held k
(1-5) trains on the other training folds and predicts fold k. Runs go to
runs/erc/meld_c0x_<mods>_seven[_test]. The recipe is unchanged.

Usage (GPU node; HF_HOME with FacebookAI/xlm-roberta-large and
MCG-NJU/videomae-base, HF_HUB_OFFLINE=1):
    python src/erc_c0x.py --part1-root <vlm_quad dir> --mods t a v --test --seeds 0
    python src/erc_c0x.py --part1-root <vlm_quad dir> --dataset meld --mods t a --test --seeds 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import require, setup_stdout

CLASSES = ["neu", "hap", "sad", "ang", "exc", "fru"]          # IEMOCAP; MELD sets SEVEN in main()
SEVEN = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
LF = chr(10)
STREAM = {"t": "trn", "a": "audio", "v": "video"}
RECIPE = dict(text_model="FacebookAI/xlm-roberta-large", video_model="MCG-NJU/videomae-base", fusion_d=512,
              num_fusion_layers=1, num_heads=8, dropout=0.3, modality_dropout=0.15, llrd_decay=0.9,
              batch_size=4, eval_batch_size=8, grad_accum=2, n_epochs=30, freeze_epochs=2, lr_text=5e-6,
              lr_video=5e-6, lr_head=5e-5, weight_decay=0.02, warmup_ratio=0.1, grad_clip=1.0, patience=6,
              min_delta=0.001, ema_decay=0.999, dirichlet_alpha=25.0, label_smoothing=0.05,
              freeze_text_layers=18, freeze_video_layers=6, max_len_text=192, max_audio_tok=64)


def soft_targets(df: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(df), len(CLASSES)), np.float32)
    for i, (s, y) in enumerate(zip(df.soft, df.y)):
        d = json.loads(s) if s else {}
        v = np.array([float(d.get(c, 0.0)) for c in CLASSES], np.float32)
        if v.sum() > 0:
            out[i] = v / v.sum()
        else:
            out[i, y] = 1.0
    return out


class Inputs:
    """audio tokens in memory, JPEG frames read on demand (h5 opened per worker)."""

    def __init__(self, in_dir: Path, ids: list[str], need_audio: bool):
        self.files, self.where, self.audio = {}, {}, {}
        sessions = sorted(int(q.stem[1:]) for q in in_dir.glob("s*.h5"))
        require(len(sessions) > 0, f"{in_dir} holds s<k>.h5 (run erc_c0x_inputs.py)")
        for k in sessions:
            p = in_dir / f"s{k}.h5"
            self.files[k] = str(p)
            with h5py.File(p, "r") as h:
                uids = [s.decode() for s in h["utt_id"][:]]
                n_fr = int(h.attrs["n_frames"])
                if need_audio:
                    lens = h["audio_len"][:]
                    au = h["audio"][:]
                    off = np.concatenate([[0], np.cumsum(lens)])
                for i, u in enumerate(uids):
                    self.where[u] = (k, i)
                    if need_audio:
                        self.audio[u] = au[off[i]:off[i + 1]]
        self.n_frames = n_fr
        missing = [u for u in ids if u not in self.where]
        require(not missing, "inputs for every utterance used", found=(len(missing), missing[:3]))
        self._h = {}

    def frames(self, u: str) -> list[np.ndarray]:
        k, i = self.where[u]
        if k not in self._h:
            self._h[k] = h5py.File(self.files[k], "r")
        vj = self._h[k]["video_jpeg"]
        return [vj[i * self.n_frames + j] for j in range(self.n_frames)]


def build_model(mods, R, p1, torch, nn):
    from transformers import AutoModel
    from videomae_fix import load_videomae

    class C0X(nn.Module):
        def __init__(self):
            super().__init__()
            D = R["fusion_d"]
            self.streams = [STREAM[m] for m in ("t", "a", "v") if m in mods]
            if "trn" in self.streams:
                self.text_enc = AutoModel.from_pretrained(R["text_model"])
                self.text_proj = nn.Linear(self.text_enc.config.hidden_size, D)
                self.trn_type_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            if "video" in self.streams:
                # attention biases loaded (videomae_fix.py), as for C0 in this study
                self.video_enc = load_videomae(R["video_model"])
                cv = self.video_enc.config
                self.t_pool = cv.num_frames // cv.tubelet_size
                self.video_proj = nn.Linear(cv.hidden_size, D)
                self.temporal_pos_emb = nn.Parameter(torch.randn(1, self.t_pool, D) * 0.02)
                self.clip_pos_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
                self.video_type_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            if "audio" in self.streams:
                self.audio_proj = nn.Sequential(nn.Linear(1024, D), nn.LayerNorm(D), nn.GELU(), nn.Dropout(R["dropout"]))
                self.audio_pos_emb = nn.Parameter(torch.randn(1, R["max_audio_tok"], D) * 0.02)
                self.audio_type_emb = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.fusion_layers = nn.ModuleList([p1.FusionLayer(self.streams, D, R["num_heads"], R["dropout"])
                                                for _ in range(R["num_fusion_layers"])])
            self.final_norms = nn.ModuleDict({m: nn.LayerNorm(D) for m in self.streams})
            self.classifier = nn.Sequential(nn.Linear(D * len(self.streams), D), nn.GELU(), nn.Dropout(R["dropout"]),
                                            nn.Linear(D, D // 2), nn.GELU(), nn.Dropout(R["dropout"]),
                                            nn.Linear(D // 2, len(CLASSES)))

        def backbones(self):
            return [getattr(self, n) for n in ("text_enc", "video_enc") if hasattr(self, n)]

        def freeze_backbones(self, freeze: bool):
            for b in self.backbones():
                for p in b.parameters():
                    p.requires_grad = not freeze

        def apply_layer_freeze(self):
            # part 1: embeddings and the first N layers of each backbone stay frozen
            for name, n in (("text_enc", R["freeze_text_layers"]), ("video_enc", R["freeze_video_layers"])):
                if hasattr(self, name):
                    enc = getattr(self, name)
                    for p in enc.embeddings.parameters():
                        p.requires_grad = False
                    for layer in enc.encoder.layer[:n]:
                        for p in layer.parameters():
                            p.requires_grad = False

        def param_groups(self):
            """part 1's groups: layer-wise lr decay on the backbones, everything else at lr_head."""
            import re
            nd = ("bias", "LayerNorm.weight", "layer_norm.weight", "layernorm.weight")
            groups = []
            for name, lr0 in (("text_enc", R["lr_text"]), ("video_enc", R["lr_video"])):
                if not hasattr(self, name):
                    continue
                n_layers = len(getattr(self, name).encoder.layer)
                buckets = {}
                for n, p in self.named_parameters():
                    if not p.requires_grad or not n.startswith(name + "."):
                        continue
                    m = re.search(rf"{name}\.encoder\.layer\.(\d+)\.", n)
                    f = (R["llrd_decay"] ** (n_layers - 1 - int(m.group(1))) if m else
                         R["llrd_decay"] ** n_layers if ".embeddings" in n else 1.0)
                    buckets.setdefault((f, any(k in n for k in nd)), []).append(p)
                groups += [{"params": ps, "lr": lr0 * f, "weight_decay": 0.0 if no_d else R["weight_decay"]}
                           for (f, no_d), ps in buckets.items()]
            head = {False: [], True: []}
            for n, p in self.named_parameters():
                if p.requires_grad and not n.startswith(("text_enc.", "video_enc.")):
                    head[any(k in n for k in nd)].append(p)
            groups += [{"params": ps, "lr": R["lr_head"], "weight_decay": 0.0 if no_d else R["weight_decay"]}
                       for no_d, ps in head.items() if ps]
            return groups

        def forward(self, b, drop=None):
            streams, pad, valid = {}, {}, {}
            if "trn" in self.streams:
                h = self.text_enc(input_ids=b["ids"], attention_mask=b["am"]).last_hidden_state
                streams["trn"] = self.text_proj(h) + self.trn_type_emb
                am = b["am"] if drop != "trn" else torch.zeros_like(b["am"])
                pad["trn"], valid["trn"] = am == 0, am != 0
            if "video" in self.streams:
                v = self.video_enc(pixel_values=b["video"]).last_hidden_state          # (B, T_pool * P, 768)
                B, N, Dv = v.shape
                v = v.view(B, self.t_pool, N // self.t_pool, Dv).mean(2)               # spatial mean per time slot
                streams["video"] = self.video_proj(v) + self.temporal_pos_emb + self.clip_pos_emb + self.video_type_emb
                ok = torch.ones(v.shape[:2], dtype=torch.bool, device=v.device)
                ok = ok if drop != "video" else torch.zeros_like(ok)
                pad["video"], valid["video"] = ~ok, ok
            if "audio" in self.streams:
                x = self.audio_proj(b["audio"])
                streams["audio"] = x + self.audio_pos_emb[:, :x.shape[1]] + self.audio_type_emb
                ok = b["audio_mask"] if drop != "audio" else torch.zeros_like(b["audio_mask"])
                pad["audio"], valid["audio"] = ~ok, ok
            for layer in self.fusion_layers:
                streams = layer(streams, pad)
            pools = []
            for m in self.streams:
                h = self.final_norms[m](streams[m])
                if m == "trn":
                    pool = h[:, 0]
                else:
                    w = valid[m].float()
                    w = torch.where(w.sum(1, keepdim=True) > 0, w, torch.ones_like(w))
                    pool = (h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-8)
                if drop == m:
                    pool = torch.zeros_like(pool)
                pools.append(pool)
            fused = torch.cat(pools, -1)
            return self.classifier(fused), fused

    return C0X()


def merge_emb(a, mod_tag: str) -> None:
    """feat_c0x<mods>.h5 in the table's row order: every session encoded by a C0x that did not train on it."""
    df = pd.read_csv(a.utts, keep_default_na=False)
    parts = {}
    name, held = (f"meld_c0x_{mod_tag}_seven", (1, 2, 3, 4, 5)) if a.dataset == "meld" else \
        (f"iemocap_c0x_{mod_tag}_six", (1, 2, 3, 4))
    srcs = [Path(a.out_root) / name / "C0x" / f"emb_seed{a.emb_seed}_held{k}.h5" for k in held]
    srcs.append(Path(a.out_root) / f"{name}_test" / "C0x" / f"emb_seed{a.emb_seed}.h5")
    for p in srcs:
        require(p.is_file(), f"{p} exists (erc_c0x.py --held k / --test with --save_emb, seed {a.emb_seed})")
        with h5py.File(p, "r") as h:
            parts.update(zip((s.decode() for s in h["utt_id"][:]), h["x"][:]))
    missing = sorted(set(df.utt_id) - set(parts))
    require(not missing, "the parts cover the table", found=(len(missing), missing[:3]))
    x = np.stack([parts[u] for u in df.utt_id])
    require(np.isfinite(x.astype(np.float32)).all(), "finite vectors")
    out = Path(a.feat_dir) / f"feat_c0x{mod_tag}.h5"
    with h5py.File(out, "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
        h.attrs["model"] = f"C0x ({mod_tag}) fused vector, seed {a.emb_seed}, out of fold by session (erc_c0x.py)"
    print(f"{x.shape} -> {out}")


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--part1-root", help="part-1 vlm_quad code directory (model.py, losses.py)")
    ap.add_argument("--merge_emb", action="store_true",
                    help="write outputs/erc/feat_c0x<mods>.h5: sessions 1-4 from the --held runs, session 5 from "
                         "the --test run, seed --emb_seed (each session encoded by a model that did not train on it)")
    ap.add_argument("--emb_seed", type=int, default=0)
    ap.add_argument("--dataset", default="iemocap", choices=["iemocap", "meld"])
    ap.add_argument("--feat_dir", default=None)
    ap.add_argument("--utts", default=None)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--mods", nargs="+", default=["t", "a", "v"], choices=["t", "a", "v"])
    ap.add_argument("--test", action="store_true", help="train on sessions 1-4, predict session 5 (the test set)")
    ap.add_argument("--held", type=int, choices=[1, 2, 3, 4, 5],
                    help="train on the other sessions of 1-4 (MELD: training folds 1-5), predict this one")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--save_emb", action="store_true")
    ap.add_argument("--epochs", type=int, default=0, help="smoke: override the recipe's 30 epochs")
    ap.add_argument("--max_train", type=int, default=0, help="smoke: only this many training utterances")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_root", default="runs/erc")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global CLASSES
    meld = a.dataset == "meld"
    if meld:
        CLASSES = SEVEN
    setup = "seven" if meld else "six"
    a.utts = a.utts or ("outputs/erc/meld_utterances.csv" if meld else "outputs/erc/iemocap_utterances_official.csv")
    a.inputs = a.inputs or ("outputs/erc/c0x_inputs_meld" if meld else "outputs/erc/c0x_inputs")
    a.feat_dir = a.feat_dir or ("outputs/erc/meld" if meld else "outputs/erc")
    require(meld or a.held != 5, "IEMOCAP: --held 1-4 (session 5 is the test set)")
    mod_tag = "".join(m for m in ("t", "a", "v") if m in a.mods)
    if a.merge_emb:
        return merge_emb(a, mod_tag)
    require(a.test != (a.held is not None), "exactly one of --test and --held k")
    require("t" in a.mods, "the text stream is part of every variant (its CLS pool is part 1's design)")
    require(a.part1_root is not None, "--part1-root")

    root = Path(a.part1_root)
    require(all((root / n).is_file() for n in ("model.py", "losses.py", "labels.py")),
            f"{root} is the part-1 vlm_quad code (model.py, losses.py, labels.py)")
    sys.path.insert(0, str(root))
    import model as p1                  # part-1 FusionLayer (read-only, imported by path)
    from losses import EMAModel         # part-1 EMA with its cold-start warm-up

    import cv2
    import torch
    from torch import nn
    from sklearn.metrics import f1_score
    from transformers import AutoTokenizer, VideoMAEImageProcessor, get_linear_schedule_with_warmup
    require(torch.cuda.is_available(), "a GPU")
    device = "cuda"
    R = dict(RECIPE)
    if a.epochs:
        R["n_epochs"] = a.epochs
    streams = [STREAM[m] for m in ("t", "a", "v") if m in a.mods]

    df = pd.read_csv(a.utts, keep_default_na=False)
    df["y"] = df[setup].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).astype(int)
    train_s = [1, 2, 3, 4, 5] if meld else [1, 2, 3, 4]
    fit_sessions = train_s if a.test else [s for s in train_s if s != a.held]
    pred_session = (7 if meld else 5) if a.test else a.held
    extra_sessions = [6] if (meld and a.test) else []          # MELD's dev split, predicted with the test run
    pool = df[df.session.isin(fit_sessions)]
    pred = df[df.session.isin([pred_session] + extra_sessions)].reset_index(drop=True)
    inp = Inputs(Path(a.inputs), pool.utt_id.tolist() + pred.utt_id.tolist(), "audio" in streams)
    tok = AutoTokenizer.from_pretrained(R["text_model"])
    vp = VideoMAEImageProcessor.from_pretrained(R["video_model"])
    v_mean = np.array(vp.image_mean, np.float32).reshape(1, 3, 1, 1)
    v_std = np.array(vp.image_std, np.float32).reshape(1, 3, 1, 1)

    class DS(torch.utils.data.Dataset):
        def __init__(self, d):
            self.u, self.t = d.utt_id.tolist(), d.text.tolist()
            self.soft = soft_targets(d) if (d.y >= 0).all() else np.zeros((len(d), len(CLASSES)), np.float32)

        def __len__(self):
            return len(self.u)

        def __getitem__(self, i):
            u = self.u[i]
            item = {"text": self.t[i] if self.t[i].strip() else ".", "soft": self.soft[i]}
            if "video" in streams:
                fr = [cv2.cvtColor(cv2.imdecode(np.asarray(j), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for j in inp.frames(u)]
                x = np.stack(fr).astype(np.float32).transpose(0, 3, 1, 2) / 255.0          # (T, C, H, W)
                item["video"] = (x - v_mean) / v_std
            if "audio" in streams:
                item["audio"] = inp.audio[u].astype(np.float32)
            return item

    def collate(items):
        b = tok([it["text"] for it in items], padding=True, truncation=True, max_length=R["max_len_text"],
                return_tensors="pt")
        out = {"ids": b["input_ids"], "am": b["attention_mask"], "soft": torch.as_tensor(np.stack([it["soft"] for it in items]))}
        if "video" in streams:
            out["video"] = torch.as_tensor(np.stack([it["video"] for it in items]))
        if "audio" in streams:
            L = max(len(it["audio"]) for it in items)
            x = np.zeros((len(items), L, 1024), np.float32)
            m = np.zeros((len(items), L), bool)
            for i, it in enumerate(items):
                x[i, :len(it["audio"])], m[i, :len(it["audio"])] = it["audio"], True
            out["audio"], out["audio_mask"] = torch.as_tensor(x), torch.as_tensor(m)
        return out

    def to_dev(b):
        return {k: v.to(device, non_blocking=True) for k, v in b.items()}

    out_dir = Path(a.out_root) / (f"{a.dataset}_c0x_{mod_tag}_{setup}" + ("_test" if a.test else "")) / f"C0x{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in a.seeds:
        t_seed = time.time()
        stem = f"seed{seed}" + ("" if a.test else f"_held{a.held}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        dialogs = pool.dialog.unique()
        val_d = set(rng.permutation(dialogs)[:max(2, int(round(0.1 * len(dialogs))))])
        tr = pool[~pool.dialog.isin(val_d) & (pool.y >= 0)]
        va = pool[pool.dialog.isin(val_d) & (pool.y >= 0)]
        if a.max_train:
            tr, va = tr.iloc[:a.max_train], va.iloc[:max(16, a.max_train // 4)]
        counts = np.maximum(np.bincount(tr.y, minlength=len(CLASSES)), 1).astype(np.float32)
        cw = len(tr) / (len(CLASSES) * counts)
        cw = torch.as_tensor(cw / cw.mean(), device=device)
        print(f"seed {seed}: streams {streams}; train on sessions {fit_sessions} ({len(tr)} utterances), "
              f"validation {len(va)} ({len(val_d)} dialogues), predict session {pred_session} ({len(pred)})", flush=True)

        g = torch.Generator()
        g.manual_seed(seed)
        dl_tr = torch.utils.data.DataLoader(DS(tr), batch_size=R["batch_size"], shuffle=True, generator=g,
                                            collate_fn=collate, num_workers=a.num_workers, drop_last=False)
        dl_va = torch.utils.data.DataLoader(DS(va), batch_size=R["eval_batch_size"], collate_fn=collate,
                                            num_workers=a.num_workers)
        model = build_model(a.mods, R, p1, torch, nn).to(device)

        def make_opt(n_epochs):
            steps = max(1, len(dl_tr) // R["grad_accum"] * n_epochs)
            opt = torch.optim.AdamW(model.param_groups())
            return opt, get_linear_schedule_with_warmup(opt, max(1, int(steps * R["warmup_ratio"])), steps)

        def train_loss(logits, soft):
            eps = R["label_smoothing"]
            t = (1 - eps) * soft + eps / len(CLASSES)
            t = t.clamp_min(1e-4)
            t = torch.distributions.Dirichlet(R["dirichlet_alpha"] * t / t.sum(-1, keepdim=True)).sample()
            per = -(t * torch.log_softmax(logits.float(), -1)).sum(-1)
            sw = cw[t.argmax(-1)]
            return (per * sw).sum() / sw.sum().clamp_min(1e-6)

        def predict(dl):
            model.eval()
            ps, fs, loss_num, loss_den = [], [], 0.0, 0.0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for b in dl:
                    b = to_dev(b)
                    logits, fused = model(b)
                    logits = logits.float()
                    per = -(b["soft"] * torch.log_softmax(logits, -1)).sum(-1)
                    sw = cw[b["soft"].argmax(-1)]
                    loss_num += float((per * sw).sum())
                    loss_den += float(sw.sum())
                    ps.append(torch.softmax(logits, -1).cpu().numpy())
                    fs.append(fused.float().cpu().numpy())
            return np.concatenate(ps), np.concatenate(fs), loss_num / max(loss_den, 1e-6)

        model.freeze_backbones(True)
        opt, sched = make_opt(R["freeze_epochs"])
        ema = EMAModel(model, R["ema_decay"])
        best_loss, best_state, best_ep, no_imp, hist = np.inf, None, 0, 0, []
        for ep in range(R["n_epochs"]):
            if ep == R["freeze_epochs"]:
                model.freeze_backbones(False)
                model.apply_layer_freeze()
                ema = EMAModel(model, R["ema_decay"])
                opt, sched = make_opt(R["n_epochs"] - R["freeze_epochs"])
            t0 = time.time()
            model.train()
            opt.zero_grad(set_to_none=True)
            tl, n = 0.0, 0
            for step, b in enumerate(dl_tr):
                b = to_dev(b)
                drop = None
                if R["modality_dropout"] > 0 and len(streams) > 1 and random.random() < R["modality_dropout"] * len(streams):
                    drop = random.choice(streams)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(b, drop=drop)
                loss = train_loss(logits, b["soft"]) / R["grad_accum"]
                loss.backward()
                tl, n = tl + float(loss) * R["grad_accum"], n + 1
                if (step + 1) % R["grad_accum"] == 0:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], R["grad_clip"])
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    ema.update(model)
            warm = ema.is_warm()
            if warm:
                ema.apply_shadow(model)
            pv, _, vloss = predict(dl_va)
            vf1 = float(f1_score(va.y, pv.argmax(1), average="weighted"))
            improved = vloss < best_loss - R["min_delta"]
            if vloss < best_loss:
                best_loss, best_ep = vloss, ep + 1
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if warm:
                ema.restore(model)
            no_imp = 0 if improved else no_imp + 1
            hist.append(dict(epoch=ep + 1, train_loss=round(tl / max(n, 1), 5), val_loss=round(vloss, 5),
                             val_wF1=round(vf1, 4), ema=bool(warm)))
            print(f"  epoch {ep + 1}: train {tl / max(n, 1):.4f}  val loss {vloss:.4f}  val wF1 {vf1:.4f}"
                  f"{'  (EMA)' if warm else ''}  ({time.time() - t0:.0f} s)", flush=True)
            if no_imp >= R["patience"]:
                print(f"  early stop: no improvement for {R['patience']} epochs", flush=True)
                break
        model.load_state_dict(best_state)
        dl_pr = torch.utils.data.DataLoader(DS(pred.assign(y=pred.y.clip(lower=0))), batch_size=R["eval_batch_size"],
                                            collate_fn=collate, num_workers=a.num_workers)
        pp, emb, _ = predict(dl_pr)
        require(np.isfinite(pp).all(), "finite predictions")
        info = dict(streams=streams, recipe=R, seed=seed, dataset=a.dataset, fit_sessions=fit_sessions,
                    pred_session=pred_session, n_train=len(tr), n_val=len(va), best_epoch=best_ep, history=hist,
                    minutes=round((time.time() - t_seed) / 60, 1))
        for sess, suffix in [(pred_session, "")] + [(e, "_dev") for e in extra_sessions]:
            lab = (pred.y.to_numpy() >= 0) & (pred.session.to_numpy() == sess)
            res = pd.DataFrame(pp[lab], columns=[f"p_{c}" for c in CLASSES])
            res.insert(0, "utt_id", pred.utt_id.to_numpy()[lab])
            res.insert(1, "session", sess)
            res.insert(2, "y", pred.y.to_numpy()[lab])
            res["fold"] = sess
            res.to_csv(out_dir / f"{stem}{suffix}.csv", index=False, float_format="%.5f", lineterminator=LF)
            if suffix == "_dev":
                info["dev_wF1"] = float(f1_score(res.y, pp[lab].argmax(1), average="weighted"))
                print(f"seed {seed}: dev wF1 {info['dev_wF1']:.4f}", flush=True)
        res = pd.read_csv(out_dir / f"{stem}.csv")
        if not a.test:    # the test set's score is read with erc_seedfloor.py, not here
            info["held_wF1"] = float(f1_score(res.y, res[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1),
                                              average="weighted"))
            print(f"seed {seed}: held session {pred_session} wF1 {info['held_wF1']:.4f}")
        (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=1) + LF, encoding="utf-8")
        if a.save_emb:
            with h5py.File(out_dir / f"emb_{stem}.h5", "w") as h:
                h.create_dataset("x", data=emb.astype(np.float16))
                h.create_dataset("utt_id", data=np.array(pred.utt_id.tolist(), dtype="S"))
        print(f"seed {seed}: best epoch {best_ep}, {info['minutes']} min -> {out_dir}/{stem}.csv", flush=True)
        del model, opt, ema, best_state
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
