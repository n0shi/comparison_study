"""ERC extension: train one approach on IEMOCAP (text + audio), node classification.

One graph per dialogue (erc_graphs.py); every utterance is a node per modality,
every utterance is context, only those with a label of the setup are targets.
The network mirrors EXIST's (train.py), with the readout per utterance
instead of per video:

  input   per modality: feature dropout, Linear, + speaker embedding (speaker's
          order of appearance in the dialogue), LayerNorm
  layers  L x [GATv2 per relation (edge attribute: dialogue distance), mean
          over relations; + each node's own Linear, residual, LayerNorm]: the own
          path keeps a node alive without edges, so C1 is the same network with
          every message empty
  C0      no layers (per-utterance MLP on the projected inputs)
  C5      no graph: a bidirectional GRU over the dialogue's utterances
  head    the utterance's modality vectors concatenated, 2-layer MLP

Stage-2 options (aimed at emotion shifts, where v1's graphs gain nothing):
  --msg gat+diff   each relation adds an EdgeConv-style message, an MLP of
                   [x_i, x_j - x_i] averaged over the neighbours: a nonlinear
                   "what differs from me" signal next to GATv2's weighted mean
  --shift_aux L    auxiliary head on the utterance vector: does the label differ
                   from the same speaker's previous labelled utterance (binary,
                   loss weight L); speakers' first utterances are not targets

Literature features with a stronger audio (stage 3):
  --lit_audio wavlm  IEMOCAP: the files' openSMILE vector (1582) is replaced by
                   our WavLM layer --wavlm_layer (1024, mean over time, looked
                   up by utt_id); text, visual and the split stay the files'

Hybrid (--pre_gru): one BiGRU layer over the dialogue's nodes (all modalities
concatenated, residual, LayerNorm) before the graph layers, as M3Net runs its
graph on a BiGRU's output; C1 with it is the same model with no edges, so
W2 --pre_gru against C1 --pre_gru is what the graph adds on top of the sequence.

Training recipe check: --class_weight inv with --lr 1e-4 --batch 16
--epochs 80 --patience 80 --weight_decay 3e-5 is M3Net's recipe (README: Adam lr 1e-4, batch 16,
80 epochs, no early stopping, 1 / frequency class weights) on our network.

Protocol (setup "cv", the default): sessions 1-4, leave one session out (4
folds, no speaker in both train and evaluation). Within a fold, 10 % of the
training dialogues (by seed) choose the epoch (early stopping on weighted F1).
Session 5 is the test set and is read only with --test (after the freeze:
train on sessions 1-4, evaluate session 5).

Output: runs/erc/<setup>/<approach><tag>/seed<s>.csv (utt_id, session, y,
p_<class>...) and summary.json (metrics per seed and of the seed ensemble).

Usage:
    python src/erc_train.py --approach W2 --seeds 0 1 2 3 4
    python src/erc_train.py --approach C1 --seeds 0 --epochs 3       # smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import erc_graphs as eg
from common import require, setup_stdout

CLASSES = {"six": ["neu", "hap", "sad", "ang", "exc", "fru"], "four": ["neu", "hap", "sad", "ang"],
           "seven": ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]}   # MELD, our track
UTTS_IEMOCAP = "outputs/erc/iemocap_utterances.csv"
MAX_SPK = 8
HEADS = 4
SCORE_HEADS = 4            # B3: weight vectors of the learned scorer (EXIST's)
NB_TABLE: dict | None = None   # B3: {"x": (N, F) every row's vector + one-hot label, "unit": (N, D) its unit vector}
LF = chr(10)


# ------------------------------------------------------------------ data
def load_feat(path: Path, ids: np.ndarray, layer: int | None = None, by_id: bool = False) -> np.ndarray:
    """rows of an h5 feature file for ids; by_id: look them up (the literature's order differs from ours)."""
    with h5py.File(path, "r") as h:
        fid = np.array([s.decode() for s in h["utt_id"][:]])
        x = h["x"][:, layer] if layer is not None else h["x"][:]
    if by_id:
        pos = pd.Series(np.arange(len(fid)), index=fid)
        require(pd.Index(ids).isin(pos.index).all(), f"{path.name} covers every utterance",
                found=int((~pd.Index(ids).isin(pos.index)).sum()))
        x = x[pos[ids].to_numpy()]
    else:
        require((fid == ids).all(), f"{path.name} rows follow the utterance table", found=int((fid != ids).sum()))
    return x.astype(np.float32)


def make_dialogues(df: pd.DataFrame, feats: dict, cls: list[str], approach: str, window: int,
                   nbr: dict | None = None, only: set | None = None, hyper_block: int = eg.HYPER_BLOCK,
                   w3: dict | None = None, w3_cap: int = 10) -> list:
    """df: utt_id, dialog, turn, speaker, y (class index, -1 = context only), soft (JSON), split, session.
    nbr (B1 / B1N / B4, erc_neighbors.py): per table row, "idx" (N, k) neighbour rows, "sim" (N, k)
    and "x" (N, F) neighbour node features; or "theme" (N,) and "theme_x" (C, F). only: dialogue ids."""
    import torch
    from torch_geometric.data import HeteroData
    mods = list(feats)
    out = []
    for dialog, g in df.groupby("dialog", sort=True):
        if only is not None and dialog not in only:
            continue
        g = g.sort_values("turn")
        rows = g.index.to_numpy()
        spk_codes = pd.factorize(g.speaker)[0]
        spk = np.minimum(spk_codes, MAX_SPK - 1)
        y = g.y.to_numpy()
        soft = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in g.soft], dtype=np.float32)
        d = HeteroData()
        for m in mods:
            d[m].x = torch.from_numpy(feats[m][rows])
            d[m].spk = torch.from_numpy(spk).long()
        d[mods[0]].y = torch.from_numpy(y).long()
        d[mods[0]].row = torch.from_numpy(rows).long()
        d[mods[0]].soft = torch.from_numpy(soft)
        shift, prev = np.full(len(y), -1), {}
        for k in range(len(y)):                       # vs the speaker's previous labelled utterance
            if y[k] >= 0:
                if spk_codes[k] in prev:
                    shift[k] = int(y[k] != prev[spk_codes[k]])
                prev[spk_codes[k]] = y[k]
        d[mods[0]].shift = torch.from_numpy(shift).long()
        links = None
        if approach in eg.W3_APPROACHES:              # the VLM's links (erc_w3_edges.py), as turn positions
            pos = {u: k for k, u in enumerate(g.utt_id)}
            links = np.array([(pos[c], pos[u]) for u in g.utt_id for c in w3.get(u, [])], np.int64).T.reshape(2, -1)
        for et, (ei, at) in eg.build(spk_codes, approach, mods, window, str(dialog), links, w3_cap).items():
            d[et].edge_index = torch.from_numpy(ei)
            d[et].edge_attr = torch.from_numpy(at)
        n = len(rows)
        if approach == "W5":                          # hyperedge nodes: features are computed in the model
            for h, mem in eg.hyperedges(spk_codes, hyper_block).items():
                d[h].num_nodes = int(mem[1].max()) + 1
                for m in mods:
                    d[h, "hyper", m].edge_index = torch.from_numpy(mem[[1, 0]].copy())
                    d[h, "hyper", m].edge_attr = torch.zeros(mem.shape[1], 1)
        if approach in ("B1", "B1N", "B3"):           # k neighbour nodes per turn (B3: the candidates)
            k = nbr["idx"].shape[1]
            d["nb"].row = torch.from_numpy(nbr["pool"][nbr["idx"][rows].reshape(-1)])   # table rows (views)
            if approach == "B3":                      # features from the model's table (NB_TABLE)
                d["nb"].num_nodes = n * k
            else:
                d["nb"].x = torch.from_numpy(nbr["x"][nbr["idx"][rows].reshape(-1)])
            dst = np.repeat(np.arange(n), k)
            for m in mods:
                d["nb", "nbr", m].edge_index = torch.from_numpy(np.stack([np.arange(n * k), dst]).astype(np.int64))
                d["nb", "nbr", m].edge_attr = torch.from_numpy(1.0 - nbr["sim"][rows].reshape(-1, 1))
        if approach == "B4":                          # one node per theme present in the dialogue
            th = nbr["theme"][rows]
            uniq, local = np.unique(th, return_inverse=True)
            d["th"].x = torch.from_numpy(nbr["theme_x"][uniq])
            for m in mods:
                d["th", "theme", m].edge_index = torch.from_numpy(np.stack([local, np.arange(n)]).astype(np.int64))
                d["th", "theme", m].edge_attr = torch.zeros(n, 1)
        d.dialog, d.session, d.split = str(dialog), int(g.session.iloc[0]), str(g.split.iloc[0])
        out.append(d)
    return out


# ------------------------------------------------------------------ model
W4_K, W4_TAU = 10, 0.1     # W4 defaults: neighbours kept per node, softmax temperature of the learned similarity
FOCAL_GAMMA = 2.0
SWFC_MU, SWFC_TAU, SWFC_ALPHA, SWFC_GAMMA = 0.4, 0.8, 0.8, 2.0   # MultiEMO's values (mu1 = 0.4, no Soft-HGR)


def swfc(z, y, freq):
    """MultiEMO's sample-weighted focal contrastive loss over the batch's labelled utterances:
    for anchor j and positive g (same label), s = exp(z_j.z_g / tau) / sum_{s != j} exp(z_j.z_s / tau);
    loss = mean_j w_j * mean_g (1 - s)^gamma * (-log s), w_j = (1 / freq_y)^alpha normalised to mean 1."""
    import torch
    z = torch.nn.functional.normalize(z, dim=-1)
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0
    sim = z @ z.T / SWFC_TAU
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    logp = sim - torch.logsumexp(sim.masked_fill(eye, float("-inf")), 1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    has = pos.any(1)
    if not has.any():
        return z.sum() * 0
    term = ((1 - logp.exp()) ** SWFC_GAMMA * -logp) * pos
    per = term.sum(1)[has] / pos.sum(1)[has]
    w = (1.0 / freq[y[has]]) ** SWFC_ALPHA
    return (w / w.mean() * per).mean()


def make_model(in_dims: dict, n_out: int, hp: dict, approach: str, aux_dims: dict | None = None):
    """in_dims: the modalities (readout); aux_dims: input sizes of aux node types with features (nb, th)."""
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv, HeteroConv, MessagePassing

    mods = list(in_dims)
    aux_dims = aux_dims or {}
    hyper = [a for a in eg.aux_types(approach) if a not in aux_dims]     # W5: computed from members
    ets = eg.edge_types(approach, mods)
    d = hp["hidden"]
    n_layers = 0 if approach in ("C0", "C5") else hp["layers"]

    class EdgeDiff(MessagePassing):
        """mean over neighbours j of MLP([x_i, x_j - x_i])"""
        def __init__(self):
            super().__init__(aggr="mean")
            self.mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(hp["dropout"]), nn.Linear(d, d))

        def forward(self, x, edge_index):
            return self.propagate(edge_index, x=x if isinstance(x, tuple) else (x, x))

        def message(self, x_i, x_j):
            return self.mlp(torch.cat([x_i, x_j - x_i], -1))

    class RelConv(nn.Module):
        def __init__(self, edge_dim: int = 1):
            super().__init__()
            self.gat = GATv2Conv(d, d // HEADS, heads=HEADS, edge_dim=edge_dim, add_self_loops=False,
                                 dropout=hp["dropout"])
            self.diff = EdgeDiff() if hp["msg"] == "gat+diff" else None

        def forward(self, x, edge_index, edge_attr=None):
            out = self.gat(x, edge_index, edge_attr=edge_attr)
            return out + self.diff(x, edge_index) if self.diff is not None else out

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.feat_drop = nn.Dropout(hp["feat_dropout"])
            self.inp = nn.ModuleDict({m: nn.Linear(n, d) for m, n in in_dims.items()})
            self.spk = nn.Embedding(MAX_SPK, d)
            self.norm_in = nn.ModuleDict({m: nn.LayerNorm(d) for m in mods})
            self.inp_aux = nn.ModuleDict({a: nn.Linear(n, d) for a, n in aux_dims.items()})
            self.norm_aux = nn.ModuleDict({a: nn.LayerNorm(d) for a in aux_dims})
            if approach == "W4":                     # learned edges: query and value maps per layer and modality
                self.w4_q = nn.ModuleList([nn.ModuleDict({m: nn.Linear(d, d) for m in mods}) for _ in range(n_layers)])
                self.w4_v = nn.ModuleList([nn.ModuleDict({m: nn.Linear(d, d) for m in mods}) for _ in range(n_layers)])
            self.convs = nn.ModuleList([
                HeteroConv({et: RelConv(2 if approach == "B3" and et[1] == "nbr" else 1) for et in ets},
                           aggr="mean") if ets else None
                for _ in range(n_layers)])
            self.own = nn.ModuleList([nn.ModuleDict({m: nn.Linear(d, d) for m in mods}) for _ in range(n_layers)])
            self.norms = nn.ModuleList([nn.ModuleDict({m: nn.LayerNorm(d) for m in mods}) for _ in range(n_layers)])
            self.drop = nn.Dropout(hp["dropout"])
            width = d * len(mods)
            if approach == "C5":
                self.gru = nn.GRU(width, width // 2, num_layers=hp["layers"], batch_first=True,
                                  bidirectional=True, dropout=hp["dropout"] if hp["layers"] > 1 else 0.0)
                self.gru_norm = nn.LayerNorm(width)
            if hp["pre_gru"]:                        # hybrid: a BiGRU over the dialogue before the graph layers
                self.pre_gru = nn.GRU(width, width // 2, num_layers=1, batch_first=True, bidirectional=True)
                self.pre_norm = nn.LayerNorm(width)
            self.head = nn.Sequential(nn.Linear(width, d), nn.GELU(), nn.Dropout(hp["dropout"]),
                                      nn.Linear(d, n_out))
            self.shift_head = nn.Linear(width, 1) if hp["shift_aux"] > 0 else None
            if approach == "B3":                     # the learned scorer (EXIST's B3), after the shared modules
                self.register_buffer("nb_table", torch.from_numpy(NB_TABLE["x"]), persistent=False)
                self.register_buffer("nb_unit", torch.from_numpy(NB_TABLE["unit"]), persistent=False)
                self.nb_score_w = nn.Parameter(torch.ones(SCORE_HEADS, NB_TABLE["unit"].shape[1]))
            self.z = None
            self.rec = None                          # --views: a list that collects the edges the model uses
            self._rows = None

        def seq(self, gru, z, b):
            """run a BiGRU over each dialogue's nodes (in dialogue order within each graph)."""
            sizes = torch.bincount(b[mods[0]].batch).tolist()
            seqs = nn.utils.rnn.pad_sequence(list(torch.split(z, sizes)), batch_first=True)
            packed = nn.utils.rnn.pack_padded_sequence(seqs, torch.tensor(sizes), batch_first=True,
                                                       enforce_sorted=False)   # the backward pass skips padding
            o, _ = gru(packed)
            o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True)
            return torch.cat([o[i, :n] for i, n in enumerate(sizes)])

        def learned(self, li: int, m: str, x, batch):
            """W4: per dialogue, each node's top-k most similar other nodes (learned cosine), softmax-weighted."""
            q = nn.functional.normalize(self.w4_q[li][m](x), dim=-1)
            v = self.w4_v[li][m](x)
            out, start = [], 0
            for n in torch.bincount(batch).tolist():
                if n < 2:
                    out.append(torch.zeros_like(v[start:start + n]))
                else:
                    qs = q[start:start + n]
                    s = qs @ qs.T - 1e4 * torch.eye(n, device=x.device)
                    val, idx = s.topk(min(hp["w4_k"], n - 1), dim=1)
                    w = torch.softmax(val / hp["w4_tau"], dim=1)
                    if self.rec is not None:
                        r = self._rows[start:start + n].cpu().numpy()
                        self.rec.append(("w4", li, m, r, r[idx.cpu().numpy()], w.detach().cpu().numpy()))
                    out.append((w.unsqueeze(-1) * v[start:start + n][idx]).sum(1))
                start += n
            return torch.cat(out)

        def forward(self, b):
            h = {m: self.norm_in[m](self.inp[m](self.feat_drop(b[m].x)) + self.spk(b[m].spk)) for m in mods}
            if hp["pre_gru"]:
                z0 = torch.cat([h[m] for m in mods], 1)
                z0 = self.pre_norm(z0 + self.drop(self.seq(self.pre_gru, z0, b)))
                h = dict(zip(mods, torch.split(z0, d, 1)))
            self._rows = b[mods[0]].row
            h_aux = {a: self.norm_aux[a](self.inp_aux[a](self.feat_drop(
                self.nb_table[b[a].row] if approach == "B3" and a == "nb" else b[a].x))) for a in aux_dims}
            ei_d = {et: b[et].edge_index for et in ets}
            ea_d = {et: b[et].edge_attr for et in ets}
            if approach == "B3":                      # keep each turn's keep_k best candidates by the learned score
                et0 = ("nb", "nbr", mods[0])
                src, dst = ei_d[et0]
                u, v = self.nb_unit[b[mods[0]].row[dst]], self.nb_unit[b["nb"].row[src]]
                w2 = self.nb_score_w.pow(2).t()                         # (dims, heads)
                sc = ((u * v) @ w2 / (((u * u) @ w2).clamp_min(1e-12).sqrt()
                                      * ((v * v) @ w2).clamp_min(1e-12).sqrt())).mean(1)
                grp = sc.view(-1, eg.B3_POOL)                            # edges come in blocks of B3_POOL per turn
                assert bool((dst.view(-1, eg.B3_POOL) == dst.view(-1, eg.B3_POOL)[:, :1]).all())
                keep = torch.zeros_like(grp, dtype=torch.bool)
                keep.scatter_(1, grp.detach().topk(hp["keep_k"], dim=1).indices, True)
                keep = keep.view(-1)
                for m in mods:
                    et = ("nb", "nbr", m)
                    ea_d[et] = torch.cat([ea_d[et][keep], sc[keep].unsqueeze(-1)], 1)
                    ei_d[et] = ei_d[et][:, keep]
                if self.rec is not None:
                    self.rec.append(("b3", b[mods[0]].row[dst].cpu().numpy(), b["nb"].row[src].cpu().numpy(),
                                     1 - b[et0].edge_attr[:, 0].cpu().numpy(), sc.detach().cpu().numpy(),
                                     keep.cpu().numpy()))
            for li, (conv, own, norm) in enumerate(zip(self.convs, self.own, self.norms)):
                hh = {**h, **h_aux}
                for a in hyper:                       # W5: a hyperedge = the mean of its members (all modalities)
                    acc = cnt = 0
                    for m in mods:
                        ei = b[a, "hyper", m].edge_index        # hyperedge -> turn
                        n_a = b[a].num_nodes
                        acc = acc + torch.zeros(n_a, d, device=h[m].device).index_add_(0, ei[0], h[m][ei[1]])
                        cnt = cnt + torch.zeros(n_a, device=h[m].device).index_add_(
                            0, ei[0], torch.ones(ei.shape[1], device=h[m].device))
                    hh[a] = acc / cnt.clamp(min=1).unsqueeze(-1)
                msg = conv(hh, ei_d, edge_attr_dict=ea_d) if conv is not None else {}
                if approach == "W4":
                    msg = {m: msg.get(m, 0) + self.learned(li, m, h[m], b[m].batch) for m in mods}
                h = {m: norm[m](h[m] + self.drop(nn.functional.gelu(own[m](h[m]) + msg.get(m, 0)))) for m in mods}
            z = torch.cat([h[m] for m in mods], 1)
            if approach == "C5":
                z = self.gru_norm(z + self.drop(self.seq(self.gru, z, b)))
            self.z = z
            return self.head(z)

    return Net()


# ------------------------------------------------------------------ training
def metrics(p: np.ndarray, y: np.ndarray, soft: np.ndarray) -> dict:
    pred = p.argmax(1)
    ok = soft.sum(1) > 0
    q = soft[ok] / soft[ok].sum(1, keepdims=True)
    ce = float(-(q * np.log(np.clip(p[ok], 1e-7, 1))).sum(1).mean()) if ok.any() else float("nan")
    return {"wF1": float(f1_score(y, pred, average="weighted")), "acc": float(accuracy_score(y, pred)),
            "mF1": float(f1_score(y, pred, average="macro")), "CE_soft": ce}


def run_fold(train: list, evals: list, in_dims: dict, n_out: int, hp: dict, approach: str, seed: int,
             device: str, mod0: str, ymod: str, val: list | None = None, aux_dims: dict | None = None,
             save: Path | None = None, cost: dict | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """val: the dialogues that choose the epoch; None = 10 % of `train` drawn by seed.
    save: write the chosen epoch's weights there. cost: filled with parameters, seconds, peak GPU memory."""
    import torch
    from torch_geometric.loader import DataLoader
    torch.manual_seed(seed)
    t_start = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if val is None:
        order = np.random.default_rng(seed).permutation(len(train))
        n_val = max(2, int(round(0.1 * len(train))))
        val = [train[i] for i in order[:n_val]]
        fit = [train[i] for i in order[n_val:]]
    else:
        fit = train
    model = make_model(in_dims, n_out, hp, approach, aux_dims).to(device)
    weight = None
    yt = torch.cat([d[ymod].y for d in fit])
    cnt = torch.bincount(yt[yt >= 0], minlength=n_out).float().clamp(min=1)
    if hp["class_weight"] == "inv":   # M3Net's recipe: 1 / class frequency of the training targets
        weight = (cnt.sum() / cnt).to(device)
    if hp["loss"] == "ce_w":          # the same, normalised to mean 1 (the loss keeps its scale)
        w = cnt.sum() / cnt
        weight = (w / w.mean()).to(device)
    freq = (cnt / cnt.sum()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(fit, batch_size=hp["batch"], shuffle=True, generator=gen)

    def predict(data):
        model.eval()
        ps, ys, rows = [], [], []
        with torch.no_grad():
            for b in DataLoader(data, batch_size=32):
                b = b.to(device)
                p = torch.softmax(model(b), -1)
                y = b[ymod].y
                m = y >= 0
                ps.append(p[m].cpu().numpy())
                ys.append(y[m].cpu().numpy())
                rows.append(b[mod0].row[m].cpu().numpy())
        return np.concatenate(ps), np.concatenate(ys), np.concatenate(rows)

    best, best_state, best_ep, wait = -1.0, None, 0, 0
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        for b in loader:
            b = b.to(device)
            y = b[ymod].y
            m = y >= 0
            if not m.any():
                continue
            logits_all = model(b)
            logits = logits_all[m]
            if hp["target"] == "soft":
                q = b[mod0].soft[m]
                keep = q.sum(1) > 0
                q = q[keep] / q[keep].sum(1, keepdim=True)
                loss = -(q * torch.log_softmax(logits[keep], -1)).sum(1).mean()
            elif hp["loss"] == "focal":       # focal loss, gamma 2
                lp = torch.log_softmax(logits, -1).gather(1, y[m][:, None]).squeeze(1)
                loss = -((1 - lp.exp()) ** FOCAL_GAMMA * lp).mean()
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[m], weight=weight)
                if hp["loss"] == "ce_swfc":   # MultiEMO's sample-weighted focal contrastive term
                    loss = (1 - SWFC_MU) * loss + SWFC_MU * swfc(model.z[m], y[m], freq)
            if hp["shift_aux"] > 0:
                sh = b[mod0].shift
                ok = sh >= 0
                if ok.any():
                    loss = loss + hp["shift_aux"] * torch.nn.functional.binary_cross_entropy_with_logits(
                        model.shift_head(model.z[ok]).squeeze(-1), sh[ok].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        p, y, _ = predict(val)
        s = f1_score(y, p.argmax(1), average="weighted")
        if s > best:
            best, best_ep, wait = s, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    t_train = time.time() - t_start
    t0 = time.time()
    p, _, rows = predict(evals)
    if cost is not None:
        cost.update(params=int(sum(x.numel() for x in model.parameters())), train_s=round(t_train, 2),
                    infer_ms_per_dialogue=round(1000 * (time.time() - t0) / max(len(evals), 1), 3),
                    peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device == "cuda" else None)
    if save is not None:
        torch.save(best_state, save)
    return p, rows, best_ep


def write_views(a, folds, in_dims, n_out, hp, aux_dims, run_dir, device, mods, w3) -> None:
    """--views: the edges each saved test model uses, as table rows (erc_graph_views.py reads them).
    kinds: graph (the built context edges, text -> text), hyper (W5 membership: hyperedge kind and index),
    nbr (B1 / B1N: the kNN neighbours), w4 (the learned top-k per layer and modality, softmax weight),
    b3 (every candidate: cosine, learned score, kept)."""
    import torch
    from torch_geometric.loader import DataLoader
    require(a.test and len(folds) == 1, "--views reads the test run (--test)")
    train, evals, held, _ = folds[0]
    out = Path(a.views)
    out.mkdir(parents=True, exist_ok=True)
    m0 = mods[0]
    recs = []
    for d in evals:                                   # the structure built before the model (seed-free)
        rows = d[m0].row.numpy()
        for et in d.edge_types:
            s_, r_, t_ = et
            ei = d[et].edge_index.numpy()
            if s_ == t_ == m0:
                recs += [dict(kind="graph", rel=r_, src=int(rows[i]), dst=int(rows[j])) for i, j in ei.T]
            elif r_ == "hyper" and t_ == m0:
                recs += [dict(kind="hyper", rel=s_, src=int(h), dst=int(rows[j]), dialog=d.dialog) for h, j in ei.T]
            elif r_ == "nbr" and t_ == m0 and a.approach != "B3":
                nb = d["nb"].row.numpy()
                recs += [dict(kind="nbr", rel=r_, src=int(nb[i]), dst=int(rows[j])) for i, j in ei.T]
    for seed in a.seeds:
        p = run_dir / f"model_seed{seed}_fold{held}.pt"
        require(p.is_file(), f"{p} exists (a --test --save_models run)")
        model = make_model(in_dims, n_out, hp, a.approach, aux_dims)
        model.load_state_dict(torch.load(p, map_location="cpu"))
        model.to(device).eval()
        model.rec = []
        with torch.no_grad():
            for b in DataLoader(evals, batch_size=32):
                model(b.to(device))
        for r in model.rec:
            if r[0] == "w4":
                _, li, m, dst, src, w = r
                recs += [dict(kind="w4", seed=seed, layer=li, mod=m, src=int(src[i, j]), dst=int(dst[i]),
                              weight=float(w[i, j])) for i in range(src.shape[0]) for j in range(src.shape[1])]
            elif r[0] == "b3":
                _, dst, src, cos, sc, keep = r
                recs += [dict(kind="b3", seed=seed, src=int(s_), dst=int(t_), cos=float(c), weight=float(v),
                              kept=bool(k)) for s_, t_, c, v, k in zip(src, dst, cos, sc, keep)]
        if a.approach == "B3":
            recs.append(dict(kind="b3_weights", seed=seed, parts={m: in_dims[m] for m in sorted(in_dims)},
                             weight=model.nb_score_w.detach().pow(2).cpu().numpy().tolist()))
    f = out / f"{a.approach}{a.tag}.jsonl"
    with open(f, "w", encoding="utf-8", newline=LF) as fh:
        for r in recs:
            fh.write(json.dumps(r) + LF)
    print(f"views: {len(recs)} records -> {f}")


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=eg.APPROACHES)
    ap.add_argument("--setup", default="six", choices=list(CLASSES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--utts", default=UTTS_IEMOCAP, help="MELD (--features ours): outputs/erc/meld_utterances.csv")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--text", default="e5", choices=["e5", "roberta", "robertaft", "robertactx", "robertains", "c0xta", "none"],
                    help="robertaft = erc_text_finetune.py (fine-tuned out of fold by session); robertactx = the "
                         "same with past, future and speaker names (MELD, --context both); robertains = the "
                         "same fine-tuning in-sample for sessions 1-4 (the literature's leak, a control); c0xta = "
                         "the fused utterance vector of C0x (t a) out of fold by session (erc_c0x.py --merge_emb; "
                         "it already holds the audio, so use it with --audio none)")
    ap.add_argument("--audio", default="wavlm", choices=["wavlm", "wavlmft", "none"],
                    help="wavlmft = erc_audio_finetune.py (fine-tuned out of fold by session)")
    ap.add_argument("--visual", default="none", choices=["none", "face"],
                    help="ours: face = erc_iemocap_faces.py (speaker's and listener's face)")
    ap.add_argument("--mocap", default="none", choices=["none", "stat", "statface", "stathead", "stathand", "tcn"],
                    help="ours, IEMOCAP: MoCap vectors (erc_mocap.py), node type m; stat* = functionals (no "
                         "training), tcn = temporal conv net out of fold by session")
    ap.add_argument("--wavlm_layer", type=int, default=12, help="take it from the probe's best layer")
    ap.add_argument("--window", type=int, default=10, help="W2 context window (turns each side)")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--feat_dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=8, help="dialogues per batch")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--target", default="hard", choices=["hard", "soft"])
    ap.add_argument("--class_weight", default="none", choices=["none", "inv"],
                    help="inv = 1 / class frequency in the loss (M3Net's IEMOCAP recipe)")
    ap.add_argument("--msg", default="gat", choices=["gat", "gat+diff"], help="graph message (stage 2)")
    ap.add_argument("--pre_gru", action="store_true",
                    help="hybrid: a BiGRU over the dialogue before the graph layers (controls: C1 / C2 with it)")
    ap.add_argument("--shift_aux", type=float, default=0.0, help="weight of the emotion-shift auxiliary loss")
    ap.add_argument("--loss", default="ce", choices=["ce", "ce_w", "focal", "ce_swfc"],
                    help="ce; ce_w = class weights 1 / frequency (mean 1); focal (gamma 2); ce_swfc = 0.6 CE + "
                         "0.4 MultiEMO's sample-weighted focal contrastive loss on the utterance vector")
    ap.add_argument("--w4_k", type=int, default=W4_K, help="W4: neighbours kept per node")
    ap.add_argument("--w4_tau", type=float, default=W4_TAU, help="W4: softmax temperature")
    ap.add_argument("--hyper_block", type=int, default=eg.HYPER_BLOCK, help="W5: turns per block hyperedge")
    ap.add_argument("--w3_cap", type=int, default=10, help="W3 / W3rnd: keep the VLM's links within this many turns")
    ap.add_argument("--w3_edges", default=None, help="W3 / W3rnd: default outputs/erc/w3/<dataset>_edges.jsonl")
    ap.add_argument("--nbr_k", type=int, default=5, help="B1 / B1N: neighbours per utterance (EXIST tuning chose 5)")
    ap.add_argument("--keep_k", type=int, default=10, help="B3: candidates kept per turn by the learned scorer")
    ap.add_argument("--views", default=None, help="no training: load the run's saved test weights (--test, "
                    "--save_models runs) and write the edges the model uses to this folder (erc_graph_views.py)")
    ap.add_argument("--n_themes", type=int, default=16, help="B4: k-means clusters (EXIST tuning chose 16)")
    ap.add_argument("--save_models", action="store_true", help="write each fold's chosen weights (for the analysis)")
    ap.add_argument("--tag", default="", help="suffix of the run folder, e.g. _w5")
    ap.add_argument("--out_root", default="runs/erc")
    ap.add_argument("--test", action="store_true",
                    help="evaluate the test split (after the freeze): ours = session 5, lit = the files' test ids")
    ap.add_argument("--features", default="ours", choices=["ours", "lit"],
                    help="ours = erc_iemocap_features.py; lit = the MMGCN / M3Net pickles (erc_lit_data.py)")
    ap.add_argument("--dataset", default="iemocap", choices=["iemocap", "meld"],
                    help="ours MELD: the raw-release track (outputs/erc/meld); dev = the release's dev split")
    ap.add_argument("--lit_dir", default="/mnt/project/perun2601420/erc_data/lit_features/m3net")
    ap.add_argument("--lit_text", default="r1", choices=["r1", "rmean"], help="RoBERTa layer 1, or the mean of the 4")
    ap.add_argument("--lit_audio", default="opensmile", choices=["opensmile", "wavlm"],
                    help="lit, IEMOCAP: the files' openSMILE audio, or our WavLM layer --wavlm_layer "
                         "(runs go to <dataset>_litwavlm<layer>_<dataset>)")
    ap.add_argument("--mods", nargs="+", default=None, choices=["t", "a", "v", "m"],
                    help="modalities (default: ours t a, lit t a v)")
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.features == "lit":
        import erc_lit_data
        print(f"lit features: {a.dataset} from {a.lit_dir}")
        df, all_feats, cls = erc_lit_data.load(a.dataset, a.lit_dir, a.lit_text, a.utts)
        tag_data = f"{a.dataset}_lit"
        if a.lit_audio == "wavlm":
            require(a.dataset == "iemocap", "our WavLM features exist for IEMOCAP only")
            all_feats["a"] = load_feat(Path(a.feat_dir) / "feat_wavlm.h5", df.utt_id.to_numpy(),
                                       layer=a.wavlm_layer, by_id=True)
            tag_data = f"{a.dataset}_litwavlm{a.wavlm_layer}"
        mods = a.mods or ["t", "a", "v"]
        feats = {m: all_feats[m] for m in mods}
    else:
        if a.dataset == "meld":               # our MELD track (erc_meld_parse.py): its own table and feature folder
            a.setup = "seven"
            if a.utts == UTTS_IEMOCAP:
                a.utts = "outputs/erc/meld_utterances.csv"
            if a.feat_dir == "outputs/erc":
                a.feat_dir = "outputs/erc/meld"
        cls = CLASSES[a.setup]
        df = pd.read_csv(a.utts, keep_default_na=False)
        df["y"] = df[a.setup].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
        if a.dataset == "iemocap":
            df["split"] = np.where(df.session == 5, "test", "train")
        require(set(df.split) <= {"train", "dev", "test"}, "splits", found=sorted(set(df.split)))
        ids0 = df.utt_id.to_numpy()
        mods = a.mods or [m for m, on in (("t", a.text != "none"), ("a", a.audio != "none"),
                                          ("v", a.visual != "none"), ("m", a.mocap != "none")) if on]
        require("v" not in mods or a.visual == "face", "visual features need --visual face")
        require("m" not in mods or (a.mocap != "none" and a.dataset == "iemocap"), "MoCap needs --mocap, IEMOCAP only")
        feats = {}
        if "t" in mods:
            feats["t"] = load_feat(Path(a.feat_dir) / f"feat_{a.text}.h5", ids0)
        if "a" in mods:
            feats["a"] = (load_feat(Path(a.feat_dir) / "feat_wavlmft.h5", ids0) if a.audio == "wavlmft" else
                          load_feat(Path(a.feat_dir) / "feat_wavlm.h5", ids0, layer=a.wavlm_layer))
        if "v" in mods:
            feats["v"] = load_feat(Path(a.feat_dir) / "feat_face.h5", ids0)
        if "m" in mods:
            feats["m"] = load_feat(Path(a.feat_dir) / f"feat_mocap_{a.mocap}.h5", ids0)
        tag_data = f"{a.dataset}_ours_{a.text}" + ((f"_wavlm{a.wavlm_layer}" if a.audio == "wavlm" else f"_{a.audio}")
                                                      if "a" in mods else "") + ("_face" if "v" in mods else "") +             (f"_mocap{a.mocap}" if "m" in mods else "")
    require(len(feats) > 0, "at least one modality")
    ids = df.utt_id.to_numpy()
    mods = list(feats)
    mod0 = mods[0]
    in_dims = {m: x.shape[1] for m, x in feats.items()}
    hp = {k: getattr(a, k) for k in ["hidden", "layers", "dropout", "feat_dropout", "lr", "weight_decay",
                                       "batch", "epochs", "patience", "target", "msg", "shift_aux",
                                       "class_weight", "pre_gru", "loss", "w4_k", "w4_tau", "hyper_block",
                                       "nbr_k", "n_themes", "keep_k"]}
    nbr_app = a.approach in eg.NBR_APPROACHES
    w3 = None
    if a.approach in eg.W3_APPROACHES:
        import erc_w3_edges
        require(a.features == "ours", "W3 edges exist for our tracks")
        src = Path(a.w3_edges or f"outputs/erc/w3/{a.dataset}_edges.jsonl")
        require(src.is_file(), f"{src} exists (erc_w3_edges.py)")
        w3 = erc_w3_edges.links(src, a.w3_cap)
        first = set(df.sort_values("turn").groupby("dialog").utt_id.first())
        need = set(df.utt_id) - first
        cover = len(need & set(w3)) / max(len(need), 1)
        require(cover >= 0.995, f"{src.name} covers the turns that have earlier turns", expected=">= 99.5 %",
                found=f"{cover:.2%}")
        print(f"W3 links from {src} (cap {a.w3_cap}): {sum(map(len, w3.values()))} links for {len(w3)} turns, "
              f"coverage {cover:.2%}")
    # B1 / B1N / B4 link to the fold's training utterances, so their dialogues are rebuilt per fold below
    dialogs = make_dialogues(df, feats, cls, "W2" if nbr_app else a.approach, a.window, hyper_block=a.hyper_block,
                             w3=w3, w3_cap=a.w3_cap)
    n_edges = sum(int(d[et].edge_index.shape[1]) for d in dialogs for et in d.edge_types)
    print(f"{a.approach} {tag_data}: {len(dialogs)} dialogues, {int((df.y >= 0).sum())} targets, classes {cls}, "
          f"modalities {in_dims}, {n_edges} edges in all, window {a.window}, device {device}")
    print("hp", json.dumps(hp))

    # folds: (train dialogues, evaluated dialogues, fold name, epoch-choosing dialogues or None)
    if a.features == "lit":
        by = {s: [d for d in dialogs if d.split == s] for s in ("train", "valid", "test")}
        print("split (dialogues):", {s: len(v) for s, v in by.items()})
        folds = [(by["train"], by["test" if a.test else "valid"], "test" if a.test else "valid", by["valid"])]
    elif a.dataset == "meld":        # train on the training split; the epoch on 10 % of its dialogues; dev or test
        ev = "test" if a.test else "dev"
        folds = [([d for d in dialogs if d.split == "train"], [d for d in dialogs if d.split == ev], ev, None)]
    elif a.test:
        folds = [([d for d in dialogs if d.session < 5], [d for d in dialogs if d.session == 5], 5, None)]
    else:
        folds = [([d for d in dialogs if d.session not in (s, 5)], [d for d in dialogs if d.session == s], s, None)
                 for s in (1, 2, 3, 4)]
    aux_dims = None
    if nbr_app:
        import erc_neighbors as en
        vec = en.utt_vectors(feats, np.arange(len(df)))
        if a.approach == "B3":                        # every row's node vector: the pool rows are the fold's
            global NB_TABLE
            yy = df.y.to_numpy()
            lab_all = np.where((yy >= 0)[:, None], np.eye(len(cls), dtype=np.float32)[np.clip(yy, 0, None)], 0.0)
            NB_TABLE = {"x": np.concatenate([vec, lab_all], 1).astype(np.float32), "unit": vec}
        dia = df.dialog.to_numpy()
        rebuilt = []
        for train, evals, held, val in folds:
            ids_tr = {d.dialog for d in train}
            pool = np.flatnonzero(df.dialog.isin(ids_tr).to_numpy() & (df.y.to_numpy() >= 0))
            py = df.y.to_numpy()[pool]
            if a.approach == "B4":
                centres, dist = en.themes(vec[pool], py, len(cls), a.n_themes, seed=0)
                nbr = {"theme": en.assign(vec, centres), "theme_x": np.concatenate([centres, dist], 1)}
            else:
                idx, sim = en.knn(vec, dia, vec[pool], dia[pool], eg.B3_POOL if a.approach == "B3" else a.nbr_k)
                lab = np.eye(len(cls), dtype=np.float32)[py]
                if a.approach == "B1N":
                    lab = np.zeros_like(lab)          # the same nodes without their labels
                nbr = {"idx": idx, "sim": sim, "pool": pool,
                       "x": None if a.approach == "B3" else np.concatenate([vec[pool], lab], 1)}
            keep = {d.dialog for d in train} | {d.dialog for d in evals} | {d.dialog for d in (val or [])}
            fd = {d.dialog: d for d in make_dialogues(df, feats, cls, a.approach, a.window, nbr, only=keep)}
            rebuilt.append(([fd[d.dialog] for d in train], [fd[d.dialog] for d in evals], held,
                            [fd[d.dialog] for d in val] if val is not None else None))
            print(f"fold {held}: pool {len(pool)} training utterances", flush=True)
        folds = rebuilt
        aux = "th" if a.approach == "B4" else "nb"
        aux_dims = {aux: int(NB_TABLE["x"].shape[1] if a.approach == "B3" else folds[0][0][0][aux].x.shape[1])}
    setup_name = a.setup if a.features == "ours" else a.dataset
    out_dir = (Path(a.out_root) / (f"{tag_data}_{setup_name}" + ("_test" if a.test else "")) /
               f"{a.approach}{a.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    y_all = df.y
    soft_all = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in df.soft], dtype=np.float32)

    if a.views:
        write_views(a, folds, in_dims, len(cls), hp, aux_dims, out_dir, device, mods, w3)
        return
    summary = {"approach": a.approach, "data": tag_data, "classes": cls, "args": vars(a), "seeds": {}}
    probs = []
    for seed in a.seeds:
        t0 = time.time()
        parts, eps, costs = [], [], []
        for k, (train, evals, held, val) in enumerate(folds):
            cost = {}
            p, rows, ep = run_fold(train, evals, in_dims, len(cls), hp, a.approach, seed * 100 + k + 1,
                                   device, mod0, mod0, val=val, aux_dims=aux_dims, cost=cost,
                                   save=out_dir / f"model_seed{seed}_fold{held}.pt" if a.save_models else None)
            parts.append(pd.DataFrame(p, columns=[f"p_{c}" for c in cls]).assign(row=rows, fold=held))
            eps.append(ep)
            costs.append(cost)
        res = pd.concat(parts).sort_values("row").reset_index(drop=True)
        res.insert(0, "utt_id", ids[res.row])
        res.insert(1, "session", df.session.to_numpy()[res.row])
        res.insert(2, "y", y_all.to_numpy()[res.row].astype(int))
        pm = res[[f"p_{c}" for c in cls]].to_numpy()
        m = metrics(pm, res.y.to_numpy(), soft_all[res.row])
        summary["seeds"][seed] = {**m, "epochs": eps, "cost": costs}
        res.drop(columns="row").to_csv(out_dir / f"seed{seed}.csv", index=False, float_format="%.5f",
                                       lineterminator=LF)
        probs.append(pm)
        print(f"seed {seed}: " + " ".join(f"{k} {v:.4f}" for k, v in m.items()) +
              f"  epochs {eps}  ({time.time() - t0:.0f} s)", flush=True)
    ens = metrics(np.mean(probs, 0), res.y.to_numpy(), soft_all[res.row])
    summary["ensemble"] = ens
    print("ensemble of seeds: " + " ".join(f"{k} {v:.4f}" for k, v in ens.items()))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + LF, encoding="utf-8")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
