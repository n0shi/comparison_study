"""EAV: train one approach on the folds of the main protocol (eav_results.md).

The network is the ERC part's (erc_train.py), one graph per 5-s segment
(eav_graphs.py):

  input    per node type: feature dropout, Linear, + position embedding
           (electrode or second), LayerNorm
  layers   L x [GATv2 per relation (edge attribute), mean over relations; + each
           node's own Linear, residual, LayerNorm]: C1 is the same network with
           every message empty; W4 adds learned top-k messages inside each
           modality, W5 hyperedge nodes (the mean of their members)
  C5       instead of the layers: a BiGRU over the 5 seconds of all modalities
  readout  attention pooling per node type, the three vectors concatenated,
           2-layer MLP, 5 classes

Fold (i, j) trains on the train segments, picks the epoch on the validation
segments (weighted F1) and saves validation and test probabilities; only the
validation score is printed. Features get the subject's zero point
(eav_data.zero_point) and are divided by the training rows' standard deviation.

Output: runs/eav/<approach><tag>/f<i><j>_s<seed>.npz (val_p, val_row, test_p,
test_row, val_wF1, epoch, seconds, params). Existing files are skipped.

Usage:
    python src/eav_train.py --approach C1 --folds 0 1 2 --seeds 42
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import eav_data
import eav_graphs as eg
from common import require, setup_stdout
from eav_splits import fold
from erc_train import FOCAL_GAMMA, SWFC_MU, swfc

HEADS = 4
W4_TAU = 0.1   # W4: softmax temperature of the learned similarity, as in the ERC part
NAMES = {"eeg": "eeg", "face": "face", "pro": "prosody"}


def node_features(x: np.ndarray, name: str) -> np.ndarray:
    """(n, 5 s, ...) -> (n, nodes, features)."""
    if name == "eeg":  # (n, 5, 30, b): one node per electrode, its 5 seconds side by side
        return np.ascontiguousarray(x.transpose(0, 2, 1, 3)).reshape(len(x), 30, -1)
    return x


def make_model(dims: dict, hp: dict, relations: list):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv, HeteroConv

    d = hp["hidden"]
    types = list(dims)
    approach = hp["approach"]

    class Sequence(nn.Module):
        """C5: per second the three modalities side by side, a BiGRU over the seconds."""

        def __init__(self):
            super().__init__()
            self.feat_drop = nn.Dropout(hp["feat_dropout"])
            sizes = {t: n * eg.N_NODES[t] // 5 if t == "eeg" else n for t, n in dims.items()}
            self.inp = nn.ModuleDict({t: nn.Linear(n, d) for t, n in sizes.items()})
            self.norm_in = nn.ModuleDict({t: nn.LayerNorm(d) for t in types})
            w = d * len(types)
            self.gru = nn.GRU(w, w // 2, num_layers=hp["layers"], batch_first=True, bidirectional=True,
                              dropout=hp["dropout"] if hp["layers"] > 1 else 0.0)
            self.norm = nn.LayerNorm(w)
            self.drop = nn.Dropout(hp["dropout"])
            self.pool = nn.Sequential(nn.Linear(w, d), nn.Tanh(), nn.Linear(d, 1))
            self.head = nn.Sequential(nn.Linear(w, d), nn.GELU(), nn.Dropout(hp["dropout"]), nn.Linear(d, 5))
            self.z = None

        def forward(self, x, ei, ea):
            B = len(x["eeg"])
            x = dict(x)
            # (B, 30 channels, 5 s x bands) -> (B, 5 s, 30 channels x bands)
            x["eeg"] = x["eeg"].reshape(B, 30, 5, -1).transpose(1, 2).reshape(B, 5, -1)
            h = torch.cat([self.norm_in[t](self.inp[t](self.feat_drop(x[t]))) for t in types], -1)
            if approach == "C5alone":    # the same BiGRU, one second at a time
                o = self.gru(h.reshape(B * 5, 1, -1))[0].reshape(B, 5, -1)
            else:
                o = self.gru(h)[0]
            h = self.norm(h + self.drop(o))
            self.z = (torch.softmax(self.pool(h), 1) * h).sum(1)
            return self.head(self.z)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.feat_drop = nn.Dropout(hp["feat_dropout"])
            self.inp = nn.ModuleDict({t: nn.Linear(n, d) for t, n in dims.items()})
            self.pos = nn.ParameterDict({t: nn.Parameter(torch.randn(eg.N_NODES[t], d) * 0.1) for t in types})
            self.norm_in = nn.ModuleDict({t: nn.LayerNorm(d) for t in types})
            self.convs = nn.ModuleList([
                HeteroConv({r: GATv2Conv(d, d // HEADS, heads=HEADS, edge_dim=1, add_self_loops=False,
                                         dropout=hp["dropout"]) for r in relations}, aggr="mean")
                if relations else None for _ in range(hp["layers"])])
            self.own = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types}) for _ in range(hp["layers"])])
            self.norms = nn.ModuleList([nn.ModuleDict({t: nn.LayerNorm(d) for t in types}) for _ in range(hp["layers"])])
            self.drop = nn.Dropout(hp["dropout"])
            self.pool = nn.ModuleDict({t: nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1)) for t in types})
            self.head = nn.Sequential(nn.Linear(d * len(types), d), nn.GELU(), nn.Dropout(hp["dropout"]),
                                      nn.Linear(d, 5))
            if approach == "W4":   # learned edges: query and value maps per layer and modality
                self.w4_q = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types})
                                           for _ in range(hp["layers"])])
                self.w4_v = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types})
                                           for _ in range(hp["layers"])])
            self.z = None

        def learned(self, li, t, x, B):
            """W4: each node's top-k most similar other nodes of its modality (learned cosine), softmax-weighted."""
            n = eg.N_NODES[t]
            q = nn.functional.normalize(self.w4_q[li][t](x), dim=-1).view(B, n, -1)
            v = self.w4_v[li][t](x).view(B, n, -1)
            s = q @ q.transpose(1, 2) - 1e4 * torch.eye(n, device=x.device)
            val, idx = s.topk(min(hp["w4_k"], n - 1), -1)
            w = torch.softmax(val / W4_TAU, -1)
            near = v[torch.arange(B, device=x.device)[:, None, None], idx]        # (B, n, k, d)
            return (w[..., None] * near).sum(2).reshape(B * n, -1)

        def forward(self, x, ei, ea):
            """x: {type: (B, nodes, F)}; ei / ea: {relation: (2, E) / (E, 1)} of the batched graph."""
            B = len(x[types[0]])
            h = {t: self.norm_in[t](self.inp[t](self.feat_drop(x[t])) + self.pos[t]).reshape(B * eg.N_NODES[t], d)
                 for t in types}
            hyper = [r for r in ei if r[0] == "h"]                                # W5
            for li, (conv, own, norm) in enumerate(zip(self.convs, self.own, self.norms)):
                nodes = h
                if hyper:   # a hyperedge = the mean of its members
                    acc = h[types[0]].new_zeros(B * eg.N_NODES["h"], d)
                    cnt = acc.new_zeros(len(acc))
                    for r in hyper:
                        he, member = ei[r]
                        acc = acc.index_add(0, he, h[r[2]][member].to(acc.dtype))
                        cnt = cnt.index_add(0, he, cnt.new_ones(len(he)))
                    nodes = {**h, "h": acc / cnt.clamp(min=1)[:, None]}
                msg = conv(nodes, ei, edge_attr_dict=ea) if conv is not None else {}
                if approach == "W4":
                    msg = {t: msg.get(t, 0) + self.learned(li, t, h[t], B) for t in types}
                h = {t: norm[t](h[t] + self.drop(nn.functional.gelu(own[t](h[t]) + msg.get(t, 0)))) for t in types}
            z = []
            for t in types:
                v = h[t].view(B, eg.N_NODES[t], d)
                z.append((torch.softmax(self.pool[t](v), 1) * v).sum(1))
            self.z = torch.cat(z, -1)
            return self.head(self.z)

    return Sequence() if approach.startswith("C5") else Net()


class Batcher:
    """The segment graphs on the GPU: a batch = node features by index + the edges offset per graph."""

    def __init__(self, x: dict, edges: dict, device: str):
        import torch
        self.x = {t: torch.from_numpy(v).to(device) for t, v in x.items()}
        self.edges = {r: (torch.from_numpy(ei).to(device), torch.from_numpy(a).to(device)) for r, (ei, a) in edges.items()}
        self.device = device

    def __call__(self, idx):
        import torch
        B = len(idx)
        x = {t: v[idx] for t, v in self.x.items()}
        g = torch.arange(B, device=self.device)
        ei, ea = {}, {}
        for r, (e, a) in self.edges.items():
            src, _, dst = r
            off = torch.stack([g * eg.N_NODES[src], g * eg.N_NODES[dst]], 1)[:, :, None]   # (B, 2, 1)
            if e.dim() == 2:                                    # the same edges for every segment
                e, a = e[None].expand(B, -1, -1), a[None].expand(B, -1, -1)
            else:                                               # C2: per segment
                e, a = e[idx], a[idx]
            ei[r] = (e + off).permute(1, 0, 2).reshape(2, -1)
            ea[r] = a.reshape(-1, 1)
        return x, ei, ea


def prepare(approach: str, eeg: str, zero: str, features: str, splits: str):
    """Segments, centred node features {type: (n, nodes, F)}, edges and labels of one approach."""
    meta, raw = eav_data.load(features, splits, "speak", (eeg, "face", "prosody"))
    raw = {"eeg": raw[eeg], "face": raw["face"], "pro": raw["prosody"]}
    centred = {t: node_features(eav_data.zero_point(meta, v, zero), t) for t, v in raw.items()}
    del raw
    edges = eg.segment_edges(approach, list(zip(meta.subject, meta.idx, meta.seg)))
    return meta, centred, edges, meta.label.to_numpy().astype(np.int64)


def fold_batcher(centred: dict, parts: dict, edges: dict, device: str) -> Batcher:
    """Features scaled per feature (and node) by this fold's training rows."""
    x = {t: (v / (v[parts["train"]].std(0) + 1e-6)).astype(np.float32) for t, v in centred.items()}
    require(all(np.isfinite(v).all() for v in x.values()), "finite features")
    return Batcher(x, edges, device)


def save_run(path: Path, r: dict) -> None:
    np.savez(path.with_suffix(".tmp.npz"), **r)      # a killed job leaves no half file behind
    path.with_suffix(".tmp.npz").replace(path)


def run_fold(batcher: Batcher, labels, parts: dict, dims: dict, hp: dict, seed: int, device: str) -> dict:
    import torch
    torch.manual_seed(seed)
    t0 = time.time()
    model = make_model(dims, hp, list(batcher.edges)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    tr, va, te = (torch.from_numpy(np.flatnonzero(parts[k])).to(device) for k in ("train", "val", "test"))
    y = torch.from_numpy(labels).to(device)
    freq = torch.bincount(y[tr], minlength=5).float() / len(tr)
    gen = torch.Generator(device=device).manual_seed(seed)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([torch.softmax(model(*batcher(b)), -1) for b in idx.split(512)]).cpu().numpy()

    y_va = labels[parts["val"]]
    best, best_state, best_ep, wait = -1.0, None, 0, 0
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        for b in tr[torch.randperm(len(tr), generator=gen, device=device)].split(hp["batch"]):
            logits = model(*batcher(b))
            if hp["loss"] == "focal":
                lp = torch.log_softmax(logits, -1).gather(1, y[b][:, None]).squeeze(1)
                loss = -((1 - lp.exp()) ** FOCAL_GAMMA * lp).mean()
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[b])
                if hp["loss"] == "ce_swfc":
                    loss = (1 - SWFC_MU) * loss + SWFC_MU * swfc(model.z, y[b], freq)
            opt.zero_grad()
            loss.backward()
            opt.step()
        s = f1_score(y_va, predict(va).argmax(1), average="weighted")
        if s > best:
            best, best_ep, wait = s, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    return dict(val_p=predict(va).astype(np.float32), val_row=np.flatnonzero(parts["val"]),
                test_p=predict(te).astype(np.float32), test_row=np.flatnonzero(parts["test"]),
                val_wF1=best, epoch=best_ep, epochs_run=ep, seconds=time.time() - t0,
                params=sum(p.numel() for p in model.parameters()))


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=eg.APPROACHES)
    ap.add_argument("--eeg", default="eeg", choices=["eeg", "eeg_car", "cbramod"])
    ap.add_argument("--zero", default="calib", choices=["calib", "subject"])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(30)), help="fold f = (i, j) = (f // 5, f % 5)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--feat_dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128, help="segments per batch")
    ap.add_argument("--loss", default="ce", choices=["ce", "focal", "ce_swfc"])
    ap.add_argument("--w4_k", type=int, default=4, help="W4: neighbours kept per node")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_root", default="runs/eav")
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out_root) / f"{a.approach}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    hp = {k: getattr(a, k) for k in ("hidden", "layers", "dropout", "feat_dropout", "lr", "weight_decay", "batch",
                                      "loss", "epochs", "patience", "w4_k", "approach")}
    meta, centred, edges, labels = prepare(a.approach, a.eeg, a.zero, a.features, a.splits)
    dims = {t: v.shape[-1] for t, v in centred.items()}
    print(f"{a.approach}{a.tag}: {len(meta)} segments, node features {dims}, device {device}")
    print("hp", json.dumps(hp), "eeg", a.eeg, "zero", a.zero)
    for f in a.folds:
        parts = fold(meta, f // 5, f % 5)
        todo = [s for s in a.seeds if not (out / f"f{f // 5}{f % 5}_s{s}.npz").is_file()]
        if not todo:
            continue
        batcher = fold_batcher(centred, parts, edges, device)
        for s in todo:
            r = run_fold(batcher, labels, parts, dims, hp, s, device)
            save_run(out / f"f{f // 5}{f % 5}_s{s}.npz", r)
            print(f"fold ({f // 5},{f % 5}) seed {s}: val wF1 {r['val_wF1']:.4f} epoch {r['epoch']}/{r['epochs_run']} "
                  f"{r['seconds']:.0f} s, {r['params'] / 1e6:.2f} M params", flush=True)


if __name__ == "__main__":
    main()
