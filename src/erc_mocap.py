"""ERC, our IEMOCAP track: motion capture (MoCap) as a third modality.

The release's per-utterance files (sentences/MOCAP_rotated: 55 face markers x
xyz with the head's motion removed; MOCAP_head: pitch, roll, yaw, translation;
MOCAP_hand: 6 hand markers x xyz), 120 frames per second. Only one actor of a
dialogue wears the markers (the letter after the session in the dialogue id),
so in about half the utterances the MoCap shows the listener: every vector
carries the flags wearer_speaks, has_mocap and the hands' valid share
(erc_results.md, "MoCap as a modality ...: plan").

Stages:
  --extract --session k   read, interpolate NaN over time, 120 -> 30 fps (mean of
                          4 frames), z-score every channel per actor (all frames
                          of that actor; no labels), clip to +-5
                          -> outputs/erc/mocap/seq_s<k>.h5 (ragged: x, offsets)
  --stats                 per channel mean, std, p10, p90, mean |velocity|, std
                          of velocity (189 x 6), columns standardised with sessions
                          1-4, + the flags -> outputs/erc/feat_mocap_stat.h5 and the
                          group versions statface / stathead / stathand
  --probe                 logistic regression, leave one session out on 1-4, on the
                          stat groups and on our text / audio vectors; overall and
                          split by wearer speaks / listens -> outputs/erc/mocap/probe.csv
  --tcn --held k          a dilated temporal conv net trained out of fold by session
                          (k = 1-4: fit the other sessions of 1-4; k = 5: fit 1-4)
                          -> outputs/erc/mocap/tcn_s<k>.h5 (128-d embedding + flags)
  --merge_tcn             -> outputs/erc/feat_mocap_tcn.h5
  --subsets RUN_A RUN_B   test: A − B (folders of seed*.csv) on utterances where the
                          wearer speaks / listens, dialogue bootstrap

The MoCap never leaves the cluster; only these vectors and aggregates are written.

Usage (from the package root):
    python src/erc_mocap.py --extract --session 1          # ... 5
    python src/erc_mocap.py --stats
    python src/erc_mocap.py --probe
    python src/erc_mocap.py --tcn --held 1                 # ... 5 (GPU)
    python src/erc_mocap.py --merge_tcn
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import require, setup_stdout

ROOT = "/mnt/project/perun2601420/erc_data/iemocap_official/IEMOCAP_full_release"
UTTS = "outputs/erc/iemocap_utterances.csv"
OUT = Path("outputs/erc/mocap")
FILES = {"face": ("MOCAP_rotated", 165), "head": ("MOCAP_head", 6), "hand": ("MOCAP_hand", 18)}
GROUPS = {"face": slice(0, 165), "head": slice(165, 171), "hand": slice(171, 189)}
N_CH = 189
DOWN = 4                    # 120 -> 30 frames per second
CLIP = 5.0
STATS = ["mean", "std", "p10", "p90", "vel_abs", "vel_std"]
SIX = ["neu", "hap", "sad", "ang", "exc", "fru"]
LF = chr(10)


def table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    df["wearer"] = df.dialog.str[:6]                                   # Ses01F: the marker-wearing actor
    df["wearer_speaks"] = (df.dialog.str[5] == df.utt_id.str.split("_").str[-1].str[0]).astype(np.float32)
    df["y"] = df["six"].map({c: i for i, c in enumerate(SIX)}).fillna(-1).astype(int)
    return df


def read_utt(root: Path, session: int, dialog: str, utt: str) -> np.ndarray | None:
    """(frames, 189) at 120 fps, NaN where a marker was lost; None if a file is missing."""
    parts = []
    for name, (folder, n) in FILES.items():
        p = root / f"Session{session}" / "sentences" / folder / dialog / f"{utt}.txt"
        if not p.is_file():
            return None
        x = pd.read_csv(p, sep=r"\s+", skiprows=2, header=None).to_numpy(np.float32)
        require(x.shape[1] == n + 2, f"{p.name} ({name}) has Frame#, Time and {n} channels", found=x.shape)
        parts.append(x[:, 2:])
    t = min(len(x) for x in parts)
    return np.concatenate([x[:t] for x in parts], 1)


def interp_nan(x: np.ndarray) -> np.ndarray:
    """linear interpolation over time per channel; a channel NaN throughout stays NaN."""
    x = x.copy()
    t = np.arange(len(x))
    for c in np.where(np.isnan(x).any(0))[0]:
        ok = ~np.isnan(x[:, c])
        if ok.sum() >= 2:
            x[:, c] = np.interp(t, t[ok], x[ok, c])
        elif ok.sum() == 1:
            x[:, c] = x[ok, c][0]
    return x


def downsample(x: np.ndarray) -> np.ndarray:
    t = max(len(x) // DOWN, 1)
    x = x[: t * DOWN] if len(x) >= DOWN else np.repeat(x[:1], DOWN, 0)
    with warnings.catch_warnings():                                   # a channel lost throughout stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x.reshape(t, DOWN, -1), 1)


def extract(a) -> None:
    df = table(a.utts)
    d = df[df.session == a.session]
    root = Path(a.root)
    seqs, hand_valid, t0 = {}, {}, time.time()
    for i, (u, dg) in enumerate(zip(d.utt_id, d.dialog)):
        x = read_utt(root, a.session, dg, u)
        if x is not None:
            hand_valid[u] = float((~np.isnan(x[:, GROUPS["hand"]])).mean())
            seqs[u] = downsample(interp_nan(x))
        if (i + 1) % 500 == 0:
            print(f"  session {a.session}: {i + 1}/{len(d)} ({time.time() - t0:.0f} s)", flush=True)
    # per-actor z-score over all of the actor's frames (no labels read)
    for actor in sorted(d.wearer.unique()):
        us = [u for u in d.utt_id[d.wearer == actor] if u in seqs]
        if not us:
            continue
        allf = np.concatenate([seqs[u] for u in us])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(allf, 0), np.nanstd(allf, 0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        for u in us:
            z = (seqs[u] - mu) / sd
            seqs[u] = np.clip(np.nan_to_num(z, nan=0.0), -CLIP, CLIP).astype(np.float16)
        print(f"  {actor}: {len(us)} utterances, {len(allf)} frames", flush=True)
    ids = d.utt_id.tolist()
    lens = np.array([len(seqs[u]) if u in seqs else 0 for u in ids], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    x = np.concatenate([seqs[u] for u in ids if u in seqs]) if seqs else np.zeros((0, N_CH), np.float16)
    flags = np.stack([d.wearer_speaks.to_numpy(np.float32), (lens > 0).astype(np.float32),
                      np.array([hand_valid.get(u, 0.0) for u in ids], np.float32)], 1)
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT / f"seq_s{a.session}.h5", "w") as h:
        h.create_dataset("x", data=x)
        h.create_dataset("offsets", data=off)
        h.create_dataset("flags", data=flags)
        h.create_dataset("utt_id", data=np.array(ids, dtype="S"))
        h.attrs["layout"] = "x[offsets[i]:offsets[i+1]] = utterance i, 30 fps, 189 channels (face 165, head 6, hand 18)"
        h.attrs["flags"] = "wearer_speaks, has_mocap, hand_valid"
    print(f"session {a.session}: {int((lens > 0).sum())}/{len(ids)} utterances with MoCap, mean {lens[lens > 0].mean():.0f} "
          f"frames -> {OUT}/seq_s{a.session}.h5")


def load_seqs(df: pd.DataFrame) -> tuple[list, np.ndarray]:
    """per table row: (T, 189) float32 or None; flags (N, 3)."""
    seq, flags = {}, {}
    for s in sorted(df.session.unique()):
        p = OUT / f"seq_s{s}.h5"
        require(p.is_file(), f"{p} exists (run --extract --session {s})")
        with h5py.File(p, "r") as h:
            x, off, fl = h["x"][:], h["offsets"][:], h["flags"][:]
            for i, u in enumerate(s.decode() for s in h["utt_id"][:]):
                seq[u] = x[off[i]:off[i + 1]].astype(np.float32) if off[i + 1] > off[i] else None
                flags[u] = fl[i]
    require(set(df.utt_id) <= set(seq), "the sequence files cover the table", found=len(set(df.utt_id) - set(seq)))
    return [seq[u] for u in df.utt_id], np.stack([flags[u] for u in df.utt_id])


def functionals(x: np.ndarray | None) -> np.ndarray:
    """(6, 189): mean, std, p10, p90, mean |velocity|, std of velocity."""
    if x is None:
        return np.zeros((len(STATS), N_CH), np.float32)
    v = np.diff(x, axis=0) if len(x) > 1 else np.zeros_like(x)
    return np.stack([x.mean(0), x.std(0), np.percentile(x, 10, 0), np.percentile(x, 90, 0),
                     np.abs(v).mean(0), v.std(0)]).astype(np.float32)


def write_feat(path: Path, x: np.ndarray, ids: list, note: str) -> None:
    require(np.isfinite(x).all(), f"{path.name}: finite")
    with h5py.File(path, "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(ids, dtype="S"))
        h.attrs["model"] = note
    print(f"{x.shape} -> {path}")


def stat_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    seqs, flags = load_seqs(df)
    f = np.stack([functionals(x) for x in seqs])                       # (N, 6, 189)
    fit = (df.session <= 4).to_numpy() & (flags[:, 1] > 0)
    mu, sd = f[fit].mean(0), f[fit].std(0)
    f = (f - mu) / np.where(sd > 1e-6, sd, 1.0)
    f[flags[:, 1] == 0] = 0.0
    return np.clip(f, -CLIP, CLIP), flags


def stats(a) -> None:
    df = table(a.utts)
    f, flags = stat_arrays(df)
    ids = df.utt_id.tolist()
    for name, sl in [("stat", slice(None))] + [(f"stat{g}", s) for g, s in GROUPS.items()]:
        x = np.concatenate([f[:, :, sl].reshape(len(f), -1), flags], 1)
        write_feat(Path(a.feat_dir) / f"feat_mocap_{name}.h5", x, ids,
                   f"MoCap functionals ({name}), per-actor z-scored, + wearer_speaks, has_mocap, hand_valid")


def probe(a) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    df = table(a.utts)
    f, flags = stat_arrays(df)
    sets = {f"mocap_{g}": np.concatenate([f[:, :, s].reshape(len(f), -1), flags], 1) for g, s in GROUPS.items()}
    sets["mocap_all"] = np.concatenate([f.reshape(len(f), -1), flags], 1)
    with h5py.File(Path(a.feat_dir) / "feat_robertaft.h5", "r") as h:
        require([s.decode() for s in h["utt_id"][:]] == df.utt_id.tolist(), "text rows follow the table")
        sets["text_robertaft"] = h["x"][:].astype(np.float32)
    with h5py.File(Path(a.feat_dir) / "feat_wavlm.h5", "r") as h:
        require([s.decode() for s in h["utt_id"][:]] == df.utt_id.tolist(), "audio rows follow the table")
        sets[f"audio_wavlm{a.wavlm_layer}"] = h["x"][:, a.wavlm_layer].astype(np.float32)
    dev = (df.session <= 4).to_numpy() & (df.y >= 0).to_numpy() & (flags[:, 1] > 0)
    y, sess, ws = df.y.to_numpy(), df.session.to_numpy(), flags[:, 0] > 0
    rows = []
    for name, x in sets.items():
        pred = np.full(len(df), -1)
        for k in (1, 2, 3, 4):
            tr, te = dev & (sess != k), dev & (sess == k)
            sc = StandardScaler().fit(x[tr])
            clf = LogisticRegression(C=a.probe_c, max_iter=3000).fit(sc.transform(x[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(x[te]))
        r = dict(features=name, dims=x.shape[1], n=int(dev.sum()))
        for sub, m in [("all", dev), ("wearer_speaks", dev & ws), ("wearer_listens", dev & ~ws)]:
            r[f"wF1_{sub}"] = float(f1_score(y[m], pred[m], average="weighted"))
        rows.append(r)
        print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "probe.csv", index=False, float_format="%.4f")
    print(f"-> {OUT}/probe.csv")


# ------------------------------------------------------------------ temporal conv net
def tcn(a) -> None:
    import torch
    from torch import nn
    from sklearn.metrics import f1_score
    require(torch.cuda.is_available(), "a GPU")
    dev_ = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    df = table(a.utts)
    seqs, flags = load_seqs(df)
    fit = [s for s in (1, 2, 3, 4) if s != a.held]
    sess, y = df.session.to_numpy(), df.y.to_numpy()
    has = flags[:, 1] > 0
    pool = np.where(np.isin(sess, fit) & (y >= 0) & has)[0]
    dialogs = df.dialog.to_numpy()
    pd_ = np.unique(dialogs[pool])
    val_d = set(rng.permutation(pd_)[:max(2, int(round(0.1 * len(pd_))))])
    va = np.array([i for i in pool if dialogs[i] in val_d])
    tr = np.array([i for i in pool if dialogs[i] not in val_d])
    held = np.where(sess == a.held)[0]
    print(f"tcn held {a.held}: fit sessions {fit} ({len(tr)} utterances, {len(va)} for the epoch), "
          f"encode {len(held)}", flush=True)
    crop, cap = int(a.crop_s * 30), int(a.cap_s * 30)

    class Block(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.norm = nn.LayerNorm(c)
            self.conv = nn.Conv1d(c, c, 5, dilation=d, padding=2 * d)
            self.drop = nn.Dropout(0.2)

        def forward(self, h, m):
            z = self.norm(h.transpose(1, 2)).transpose(1, 2)
            return (h + self.drop(nn.functional.gelu(self.conv(z)))) * m

    class TCN(nn.Module):
        def __init__(self, c=192, emb=128):
            super().__init__()
            self.inp = nn.Conv1d(N_CH, c, 1)
            self.blocks = nn.ModuleList([Block(c, d) for d in (1, 2, 4, 8)])
            self.proj = nn.Linear(2 * c, emb)
            self.head = nn.Sequential(nn.GELU(), nn.Dropout(0.3), nn.Linear(emb + 3, len(SIX)))

        def forward(self, x, mask, fl):
            m = mask[:, None, :].float()
            h = self.inp(x) * m
            for b in self.blocks:
                h = b(h, m)
            n = m.sum(-1).clamp(min=1)
            mu = (h * m).sum(-1) / n
            sd = ((((h - mu[..., None]) ** 2) * m).sum(-1) / n + 1e-5).sqrt()
            e = self.proj(torch.cat([mu, sd], 1))
            return e, self.head(torch.cat([e, fl], 1))

    def batch(idx, train):
        xs = []
        for i in idx:
            x = seqs[i]
            if train and len(x) > crop:
                s = rng.integers(0, len(x) - crop + 1)
                x = x[s:s + crop]
            elif len(x) > cap:
                x = x[:cap]
            if train:
                x = x + rng.normal(0, a.noise, x.shape).astype(np.float32)
                for _ in range(2):                                     # time masks
                    w = int(rng.integers(0, max(1, len(x) // 10) + 1))
                    s = int(rng.integers(0, max(1, len(x) - w) + 1))
                    x[s:s + w] = 0
                x = x * (rng.random(N_CH) > a.ch_drop).astype(np.float32)   # channel dropout
            xs.append(x)
        t = max(len(x) for x in xs)
        xb = np.zeros((len(xs), N_CH, t), np.float32)
        mb = np.zeros((len(xs), t), bool)
        for j, x in enumerate(xs):
            xb[j, :, :len(x)] = x.T
            mb[j, :len(x)] = True
        return (torch.from_numpy(xb).to(dev_), torch.from_numpy(mb).to(dev_),
                torch.from_numpy(flags[idx]).to(dev_))

    def run(model, idx):
        model.eval()
        es, ps = [], []
        srt = np.argsort([len(seqs[i]) for i in idx], kind="stable")     # similar lengths per batch
        with torch.no_grad():
            order = idx[srt]
            for k in range(0, len(order), 64):
                e, lg = model(*batch(order[k:k + 64], False))
                es.append(e.cpu().numpy())
                ps.append(lg.argmax(1).cpu().numpy())
        e_out, p_out = np.empty((len(idx), es[0].shape[1]), np.float32), np.empty(len(idx), np.int64)
        e_out[srt], p_out[srt] = np.concatenate(es), np.concatenate(ps)
        return e_out, p_out

    model = TCN().to(dev_)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * int(np.ceil(len(tr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    best, best_state, hist = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        perm = rng.permutation(tr)
        for k in range(0, len(perm), a.batch):
            idx = perm[k:k + a.batch]
            _, lg = model(*batch(idx, True))
            loss = nn.functional.cross_entropy(lg, torch.from_numpy(y[idx]).to(dev_), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        _, pv = run(model, va)
        f = float(f1_score(y[va], pv, average="weighted"))
        hist.append(dict(epoch=ep, loss=tot / len(tr), valid_wF1=f))
        print(f"epoch {ep}: loss {tot / len(tr):.4f}, inner-valid wF1 {f:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if f > best:
            best, best_state = f, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    hm = held[has[held]]
    e, p = run(model, hm)
    emb = np.zeros((len(held), e.shape[1]), np.float32)
    emb[np.searchsorted(held, hm)] = e
    info = dict(held=a.held, fit_sessions=fit, epochs=a.epochs, lr=a.lr, batch=a.batch, seed=a.seed, history=hist,
                chosen=int(np.argmax([h["valid_wF1"] for h in hist]) + 1))
    if a.held != 5:                                                    # never the test set's labels
        lab = y[hm] >= 0
        info["held_wF1"] = float(f1_score(y[hm][lab], p[lab], average="weighted"))
        w = flags[hm][lab, 0] > 0
        info["held_wF1_wearer_speaks"] = float(f1_score(y[hm][lab][w], p[lab][w], average="weighted"))
        info["held_wF1_wearer_listens"] = float(f1_score(y[hm][lab][~w], p[lab][~w], average="weighted"))
        print(f"held {a.held}: wF1 {info['held_wF1']:.4f} (speaks {info['held_wF1_wearer_speaks']:.4f}, "
              f"listens {info['held_wF1_wearer_listens']:.4f})", flush=True)
    x = np.concatenate([emb, flags[held]], 1)
    write_feat(OUT / f"tcn_s{a.held}.h5", x, df.utt_id.to_numpy()[held].tolist(), "MoCap TCN, out of fold by session")
    (OUT / f"tcn_s{a.held}.json").write_text(json.dumps(info, indent=1) + LF, encoding="utf-8")


def merge_tcn(a) -> None:
    df = table(a.utts)
    parts = {}
    for k in (1, 2, 3, 4, 5):
        with h5py.File(OUT / f"tcn_s{k}.h5", "r") as h:
            for u, x in zip((s.decode() for s in h["utt_id"][:]), h["x"][:]):
                parts[u] = x
    require(set(parts) == set(df.utt_id), "the five parts cover the table exactly",
            found=len(set(parts) ^ set(df.utt_id)))
    write_feat(Path(a.feat_dir) / "feat_mocap_tcn.h5", np.stack([parts[u] for u in df.utt_id]).astype(np.float32),
               df.utt_id.tolist(), "MoCap TCN embedding (128) out of fold by session + wearer_speaks, has_mocap, "
                                   "hand_valid (erc_mocap.py)")


def subsets(a) -> None:
    from erc_analysis import boot_diff
    df = table(a.utts).set_index("utt_id")

    def ens(run: Path) -> pd.DataFrame:
        fs = sorted(run.glob("seed*.csv"))
        require(len(fs) > 0, f"{run} has seeds")
        ds = [pd.read_csv(f) for f in fs]
        pcols = [c for c in ds[0].columns if c.startswith("p_")]
        return ds[0][["utt_id", "y"]].copy(), np.mean([d[pcols].to_numpy() for d in ds], 0)

    (ra, pa), (rb, pb) = ens(Path(a.subsets[0])), ens(Path(a.subsets[1]))
    require((ra.utt_id.to_numpy() == rb.utt_id.to_numpy()).all(), "the two runs score the same utterances")
    y = ra.y.to_numpy()
    ws = df.loc[ra.utt_id, "wearer_speaks"].to_numpy() > 0
    has = np.ones(len(ra), bool)
    dlg = df.loc[ra.utt_id, "dialog"].to_numpy()
    rng = np.random.default_rng(0)
    for name, m in [("all", has), ("wearer_speaks", has & ws), ("wearer_listens", has & ~ws)]:
        point, lo, hi = boot_diff(pa[m], pb[m], y[m], dlg[m], 1000, rng)
        print(f"{name:15s} n {int(m.sum()):5d}  A − B wF1 {point[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  "
              f"acc {point[1]:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]", flush=True)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default=UTTS)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--session", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe_c", type=float, default=0.05)
    ap.add_argument("--wavlm_layer", type=int, default=17)
    ap.add_argument("--tcn", action="store_true")
    ap.add_argument("--held", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--merge_tcn", action="store_true")
    ap.add_argument("--subsets", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop_s", type=float, default=10.0)
    ap.add_argument("--cap_s", type=float, default=30.0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--ch_drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.extract:
        require(a.session is not None, "--extract needs --session")
        extract(a)
    elif a.stats:
        stats(a)
    elif a.probe:
        probe(a)
    elif a.tcn:
        require(a.held is not None, "--tcn needs --held")
        tcn(a)
    elif a.merge_tcn:
        merge_tcn(a)
    elif a.subsets:
        subsets(a)
    else:
        ap.error("one of --extract, --stats, --probe, --tcn, --merge_tcn, --subsets")


if __name__ == "__main__":
    main()
