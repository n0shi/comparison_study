"""EAV: train one approach on the folds of the main protocol (eav_results.md).

The network is the ERC part's (erc_train.py), one graph per 5-s segment
(eav_graphs.py):

  input    per node type: feature dropout, Linear, + position embedding
           (electrode or second), LayerNorm
  layers   L x [GATv2 per relation (edge attribute), mean over relations; + each
           node's own Linear, residual, LayerNorm]: C1 is the same network with
           every message empty; W4 adds learned top-k messages inside each
           modality, W5 hyperedge nodes (the mean of their members), B* nodes
           made from training segments (neighbours or a theme)
  C5       instead of the layers: a BiGRU over the 5 seconds of all modalities
  readout  attention pooling per node type, the three vectors concatenated,
           [RG, VG: a graph / RS, VS: a BiGRU over the segments of a group,]
           2-layer MLP, 5 classes
DGCNN and RGNN are eav_anchors.py.

Fold (i, j) trains on the train segments, picks the epoch on the validation
segments (weighted F1) and saves validation and test probabilities; only the
validation score is printed. Features get the subject's zero point
(eav_data.zero_point) and are divided by the training rows' standard deviation.

Output: runs/eav/<approach><tag>/f<i><j>_s<seed>.npz (val_p, val_row, test_p,
test_row, val_wF1, epoch, seconds, params; with ablate test_p_drop0..4, the
test probabilities with one EEG band at the zero point). Existing files are
skipped.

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
from eav_anchors import make_anchor
from eav_splits import fold
from erc_train import FOCAL_GAMMA, SWFC_MU, swfc

HEADS = 4
W4_TAU = 0.1      # W4: softmax temperature of the learned similarity, as in the ERC part
SCORE_HEADS = 4   # B3: weight vectors of the learned scorer, as in the ERC part


def node_features(x: np.ndarray, name: str) -> np.ndarray:
    """(n, 5 s, ...) -> (n, nodes, features)."""
    if name == "eeg":    # (n, 5, 30, b): one node per electrode, its 5 seconds side by side
        return np.ascontiguousarray(x.transpose(0, 2, 1, 3)).reshape(len(x), 30, -1)
    if name == "eegt":   # one node per electrode and second, node = second * 30 + channel
        return np.ascontiguousarray(x).reshape(len(x), 150, -1)
    return x


def make_model(dims: dict, hp: dict, relations: list):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv, HeteroConv

    d = hp["hidden"]
    types = list(dims)
    approach = hp["approach"]
    if approach in eg.ANCHORS:
        return make_anchor(approach, dims["eeg"], hp)
    between = approach in eg.BETWEEN
    if between:
        relations = list(relations) + [("nb", "nbr", t) for t in types]

    def gat(edge_dim=1, dim=d):
        return GATv2Conv(dim, dim // HEADS, heads=HEADS, edge_dim=edge_dim, add_self_loops=False,
                         dropout=hp["dropout"])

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
            B = len(x[types[0]])
            x = dict(x)
            if "eeg" in types:   # (B, 30 channels, 5 s x bands) -> (B, 5 s, 30 channels x bands)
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
                HeteroConv({r: gat(2 if approach == "B3" and r[1] == "nbr" else 1) for r in relations}, aggr="mean")
                if relations else None for _ in range(hp["layers"])])
            self.own = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types}) for _ in range(hp["layers"])])
            self.norms = nn.ModuleList([nn.ModuleDict({t: nn.LayerNorm(d) for t in types}) for _ in range(hp["layers"])])
            self.drop = nn.Dropout(hp["dropout"])
            self.pool = nn.ModuleDict({t: nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1)) for t in types})
            w = d * len(types)
            self.head = nn.Sequential(nn.Linear(w, d), nn.GELU(), nn.Dropout(hp["dropout"]), nn.Linear(d, 5))
            if approach == "W4":   # learned edges: query and value maps per layer and modality
                self.w4_q = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types})
                                           for _ in range(hp["layers"])])
                self.w4_v = nn.ModuleList([nn.ModuleDict({t: nn.Linear(d, d) for t in types})
                                           for _ in range(hp["layers"])])
            if between:            # the input layer of the neighbour / theme nodes
                self.inp_aux = nn.Linear(hp["aux_dim"], d)
                self.norm_aux = nn.LayerNorm(d)
            if approach == "B3":
                self.score_w = nn.Parameter(torch.ones(SCORE_HEADS, hp["aux_dim"] - 5))
            if approach in ("RG", "VG"):
                self.ctx_past = nn.ModuleList([gat(dim=w) for _ in range(hp["layers"])])
                self.ctx_fut = nn.ModuleList([gat(dim=w) for _ in range(hp["layers"])])
                self.ctx_own = nn.ModuleList([nn.Linear(w, w) for _ in range(hp["layers"])])
                self.ctx_norm = nn.ModuleList([nn.LayerNorm(w) for _ in range(hp["layers"])])
            if approach in ("RS", "VS"):
                self.ctx_gru = nn.GRU(w, w // 2, num_layers=hp["layers"], batch_first=True, bidirectional=True,
                                      dropout=hp["dropout"] if hp["layers"] > 1 else 0.0)
                self.ctx_out = nn.LayerNorm(w)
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

        def neighbour_edges(self, x, B):
            """B*: the aux nodes of each segment and their edges to all its nodes."""
            nb, sim = x["nb"], x["nbsim"]                                         # (B, k, F), (B, k)
            attr = (1 - sim)[..., None]
            if approach == "B3":              # keep the keep_k best candidates by the learned weighted cosine
                u, v = x["q"], nb[..., :-5]
                w2 = self.score_w.pow(2).t()                                      # (F - 5, heads)
                num = (u[:, None] * v) @ w2
                den = (((u * u) @ w2)[:, None] * ((v * v) @ w2)).clamp_min(1e-12).sqrt()
                sc = (num / den).mean(-1)
                keep = sc.detach().topk(hp["keep_k"], 1).indices
                nb = nb.gather(1, keep[..., None].expand(-1, -1, nb.shape[-1]))
                attr = torch.stack([attr[..., 0].gather(1, keep), sc.gather(1, keep)], -1)
            k = nb.shape[1]
            hn = self.norm_aux(self.inp_aux(self.feat_drop(nb))).reshape(B * k, d)
            g = torch.arange(B, device=nb.device)
            ei, ea = {}, {}
            for t in types:
                n = eg.N_NODES[t]
                src = (g * k)[:, None, None] + torch.arange(k, device=nb.device)[None, :, None]
                dst = (g * n)[:, None, None] + torch.arange(n, device=nb.device)[None, None, :]
                ei[("nb", "nbr", t)] = torch.stack([src.expand(B, k, n).reshape(-1), dst.expand(B, k, n).reshape(-1)])
                ea[("nb", "nbr", t)] = attr[:, :, None].expand(B, k, n, attr.shape[-1]).reshape(-1, attr.shape[-1])
            return hn, ei, ea

        def context(self, z, K):
            """RG / VG: a graph, RS / VS: a BiGRU over the K segments of each group."""
            w = z.shape[-1]
            if approach in ("RS", "VS"):
                o = self.ctx_gru(z.reshape(-1, K, w))[0].reshape(-1, w)
                return self.ctx_out(z + self.drop(o))
            a, b = torch.triu_indices(K, K, 1, device=z.device)          # a earlier than b
            off = torch.arange(len(z) // K, device=z.device)[:, None] * K
            gap = ((b - a).float() / (K - 1)).repeat(len(z) // K)[:, None]
            a, b = (a[None] + off).reshape(-1), (b[None] + off).reshape(-1)
            past, fut = torch.stack([a, b]), torch.stack([b, a])
            for conv_p, conv_f, own, norm in zip(self.ctx_past, self.ctx_fut, self.ctx_own, self.ctx_norm):
                msg = (conv_p(z, past, gap) + conv_f(z, fut, gap)) / 2
                z = norm(z + self.drop(nn.functional.gelu(own(z) + msg)))
            return z

        def forward(self, x, ei, ea):
            """x: {type: (B, nodes, F)}; ei / ea: {relation: (2, E) / (E, 1)} of the batched graph."""
            B = len(x[types[0]])
            h = {t: self.norm_in[t](self.inp[t](self.feat_drop(x[t])) + self.pos[t]).reshape(B * eg.N_NODES[t], d)
                 for t in types}
            aux = {}
            if between:
                aux["nb"], nb_ei, nb_ea = self.neighbour_edges(x, B)
                ei, ea = {**ei, **nb_ei}, {**ea, **nb_ea}
            hyper = [r for r in ei if r[0] == "h"]                                # W5
            for li, (conv, own, norm) in enumerate(zip(self.convs, self.own, self.norms)):
                nodes = {**h, **aux}
                if hyper:   # a hyperedge = the mean of its members
                    acc = h[types[0]].new_zeros(B * eg.N_NODES["h"], d)
                    cnt = acc.new_zeros(len(acc))
                    for r in hyper:
                        he, member = ei[r]
                        acc = acc.index_add(0, he, h[r[2]][member].to(acc.dtype))
                        cnt = cnt.index_add(0, he, cnt.new_ones(len(he)))
                    nodes["h"] = acc / cnt.clamp(min=1)[:, None]
                msg = conv(nodes, ei, edge_attr_dict=ea) if conv is not None else {}
                if approach == "W4":
                    msg = {t: msg.get(t, 0) + self.learned(li, t, h[t], B) for t in types}
                h = {t: norm[t](h[t] + self.drop(nn.functional.gelu(own[t](h[t]) + msg.get(t, 0)))) for t in types}
            z = []
            for t in types:
                v = h[t].view(B, eg.N_NODES[t], d)
                z.append((torch.softmax(self.pool[t](v), 1) * v).sum(1))
            self.z = torch.cat(z, -1)
            if approach in eg.CONTEXT:
                self.z = self.context(self.z, hp["group"])
            return self.head(self.z)

    return Sequence() if approach.startswith("C5") else Net()


class Batcher:
    """The segment graphs on the GPU: a batch = node features by index + the edges offset per graph.
    groups (G, K): the segment rows read together (context approaches), K = 1 otherwise."""

    def __init__(self, x: dict, edges: dict, device: str, groups: np.ndarray | None = None):
        import torch
        self.x = {t: torch.from_numpy(v).to(device) for t, v in x.items()}
        self.edges = {r: (torch.from_numpy(ei).to(device), torch.from_numpy(a).to(device)) for r, (ei, a) in edges.items()}
        self.device = device
        n = len(next(iter(x.values())))
        self.groups = np.arange(n)[:, None] if groups is None else groups
        self.nb = None

    def set_nb(self, table: np.ndarray, idx: np.ndarray, sim: np.ndarray, q: np.ndarray | None = None):
        """B*: node features table (M, F); per segment the rows of its aux nodes (n, k) and their cosines."""
        import torch
        self.nb = [None if v is None else torch.from_numpy(v).to(self.device) for v in (table, idx, sim, q)]

    def __call__(self, idx):
        import torch
        B = len(idx)
        x = {t: v[idx] for t, v in self.x.items()}
        if self.nb is not None:
            table, rows, sim, q = self.nb
            x["nb"], x["nbsim"] = table[rows[idx]], sim[idx]
            if q is not None:
                x["q"] = q[idx]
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


def prepare(approach: str, eeg: str, zero: str, features: str, splits: str, only: str | None = None,
            task: str = "speak", audio: str = "prosody"):
    """Segments, centred node features {type: (n, nodes, F)}, edges and labels of one approach."""
    if approach in eg.ANCHORS:
        only = "eeg"
    eeg_type = "eegt" if approach in ("C1t", "W2t") else "eeg"
    names = {eeg_type: eeg, "face": "face", "pro": audio}
    if only is not None:
        names = {t: v for t, v in names.items() if t == {"eeg": eeg_type}.get(only, only)}
    meta, raw = eav_data.load(features, splits, task, tuple(names.values()))
    centred = {t: node_features(eav_data.zero_point(meta, raw.pop(v), zero), t) for t, v in names.items()}
    edges = eg.segment_edges(approach, list(zip(meta.subject, meta.idx, meta.seg)))
    edges = {r: e for r, e in edges.items() if r[0] in (*centred, "h") and r[2] in centred}
    return meta, centred, edges, meta.label.to_numpy().astype(np.int64)


def fold_batcher(centred: dict, parts: dict, edges: dict, device: str, groups: np.ndarray | None = None) -> Batcher:
    """Features scaled per feature (and node) by this fold's training rows."""
    x = {t: (v / (v[parts["train"]].std(0) + 1e-6)).astype(np.float32) for t, v in centred.items()}
    require(all(np.isfinite(v).all() for v in x.values()), "finite features")
    return Batcher(x, edges, device, groups)


def save_run(path: Path, r: dict) -> None:
    np.savez(path.with_suffix(".tmp.npz"), **r)      # a killed job leaves no half file behind
    path.with_suffix(".tmp.npz").replace(path)


def run_fold(batcher: Batcher, labels, parts: dict, dims: dict, hp: dict, seed: int, device: str,
             ablate: bool = False) -> dict:
    import torch
    torch.manual_seed(seed)
    t0 = time.time()
    groups = batcher.groups
    K = groups.shape[1]
    model = make_model(dims, {**hp, "group": K}, list(batcher.edges)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    rows = {k: groups[parts[k][groups].all(1)] for k in ("train", "val", "test")}    # groups wholly in a part
    tr, va, te = (torch.from_numpy(rows[k]).to(device) for k in ("train", "val", "test"))
    y = torch.from_numpy(labels).to(device)
    freq = torch.bincount(y[tr.reshape(-1)], minlength=5).float() / tr.numel()
    gen = torch.Generator(device=device).manual_seed(seed)
    batch = max(1, hp["batch"] // K)

    def predict(units, drop_band=None):
        model.eval()
        out = []
        with torch.no_grad():
            for b in units.split(max(1, 512 // K)):
                x, ei, ea = batcher(b.reshape(-1))
                if drop_band is not None:            # node features are (5 seconds, bands) side by side
                    x["eeg"] = x["eeg"].clone()
                    x["eeg"][..., drop_band::5] = 0
                out.append(torch.softmax(model(x, ei, ea), -1))
        return torch.cat(out).cpu().numpy().astype(np.float32)

    y_va = labels[rows["val"].reshape(-1)]
    best, best_state, best_ep, wait = -1.0, None, 0, 0
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        for u in tr[torch.randperm(len(tr), generator=gen, device=device)].split(batch):
            b = u.reshape(-1)
            if len(b) < 2:               # DGCNN's batch norm needs two
                continue
            logits = model(*batcher(b))
            if hp["loss"] == "focal":
                lp = torch.log_softmax(logits, -1).gather(1, y[b][:, None]).squeeze(1)
                loss = -((1 - lp.exp()) ** FOCAL_GAMMA * lp).mean()
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[b])
                if hp["loss"] == "ce_swfc":
                    loss = (1 - SWFC_MU) * loss + SWFC_MU * swfc(model.z, y[b], freq)
            if hasattr(model, "penalty"):
                loss = loss + model.penalty()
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
    r = dict(val_p=predict(va), val_row=rows["val"].reshape(-1), test_p=predict(te), test_row=rows["test"].reshape(-1),
             val_wF1=best, epoch=best_ep, epochs_run=ep, seconds=time.time() - t0,
             params=sum(p.numel() for p in model.parameters()))
    if ablate:
        r.update({f"test_p_drop{i}": predict(te, i) for i in range(5)})
    return r


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=[a for a in eg.APPROACHES if a not in eg.BETWEEN + eg.CONTEXT],
                    help="context and between-example approaches run through eav_tune.py")
    ap.add_argument("--eeg", default="eeg", choices=["eeg", "eeg40", "eeg_car", "cbramod"])
    ap.add_argument("--audio", default="prosody", help="prosody or wavlm<layer>")
    ap.add_argument("--only", default=None, choices=["eeg", "face", "pro"])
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
    meta, centred, edges, labels = prepare(a.approach, a.eeg, a.zero, a.features, a.splits, a.only, audio=a.audio)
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
