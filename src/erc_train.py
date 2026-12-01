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

CLASSES = {"six": ["neu", "hap", "sad", "ang", "exc", "fru"], "four": ["neu", "hap", "sad", "ang"]}
MAX_SPK = 8
HEADS = 4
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


def make_dialogues(df: pd.DataFrame, feats: dict, cls: list[str], approach: str, window: int) -> list:
    """df: utt_id, dialog, turn, speaker, y (class index, -1 = context only), soft (JSON), split, session."""
    import torch
    from torch_geometric.data import HeteroData
    mods = list(feats)
    out = []
    for dialog, g in df.groupby("dialog", sort=True):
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
        for et, (ei, at) in eg.build(spk_codes, approach, mods, window, str(dialog)).items():
            d[et].edge_index = torch.from_numpy(ei)
            d[et].edge_attr = torch.from_numpy(at)
        d.dialog, d.session, d.split = str(dialog), int(g.session.iloc[0]), str(g.split.iloc[0])
        out.append(d)
    return out


# ------------------------------------------------------------------ model
def make_model(in_dims: dict, n_out: int, hp: dict, approach: str):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import GATv2Conv, HeteroConv, MessagePassing

    mods = list(in_dims)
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
        def __init__(self):
            super().__init__()
            self.gat = GATv2Conv(d, d // HEADS, heads=HEADS, edge_dim=1, add_self_loops=False, dropout=hp["dropout"])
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
            self.convs = nn.ModuleList([
                HeteroConv({et: RelConv() for et in ets}, aggr="mean") if ets else None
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
            self.z = None

        def seq(self, gru, z, b):
            """run a BiGRU over each dialogue's nodes (in dialogue order within each graph)."""
            sizes = torch.bincount(b[mods[0]].batch).tolist()
            seqs = nn.utils.rnn.pad_sequence(list(torch.split(z, sizes)), batch_first=True)
            packed = nn.utils.rnn.pack_padded_sequence(seqs, torch.tensor(sizes), batch_first=True,
                                                       enforce_sorted=False)   # the backward pass skips padding
            o, _ = gru(packed)
            o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True)
            return torch.cat([o[i, :n] for i, n in enumerate(sizes)])

        def forward(self, b):
            h = {m: self.norm_in[m](self.inp[m](self.feat_drop(b[m].x)) + self.spk(b[m].spk)) for m in mods}
            if hp["pre_gru"]:
                z0 = torch.cat([h[m] for m in mods], 1)
                z0 = self.pre_norm(z0 + self.drop(self.seq(self.pre_gru, z0, b)))
                h = dict(zip(mods, torch.split(z0, d, 1)))
            ei_d = {et: b[et].edge_index for et in ets}
            ea_d = {et: b[et].edge_attr for et in ets}
            for conv, own, norm in zip(self.convs, self.own, self.norms):
                msg = conv(h, ei_d, edge_attr_dict=ea_d) if conv is not None else {}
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
             device: str, mod0: str, ymod: str, val: list | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """val: the dialogues that choose the epoch; None = 10 % of `train` drawn by seed."""
    import torch
    from torch_geometric.loader import DataLoader
    torch.manual_seed(seed)
    if val is None:
        order = np.random.default_rng(seed).permutation(len(train))
        n_val = max(2, int(round(0.1 * len(train))))
        val = [train[i] for i in order[:n_val]]
        fit = [train[i] for i in order[n_val:]]
    else:
        fit = train
    model = make_model(in_dims, n_out, hp, approach).to(device)
    weight = None
    if hp["class_weight"] == "inv":   # M3Net's recipe: 1 / class frequency of the training targets
        yt = torch.cat([d[ymod].y for d in fit])
        cnt = torch.bincount(yt[yt >= 0], minlength=n_out).float().clamp(min=1)
        weight = (cnt.sum() / cnt).to(device)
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
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[m], weight=weight)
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
    p, _, rows = predict(evals)
    return p, rows, best_ep


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=eg.APPROACHES)
    ap.add_argument("--setup", default="six", choices=list(CLASSES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--text", default="e5", choices=["e5", "roberta", "robertaft", "robertains", "c0xta", "none"],
                    help="robertaft = erc_text_finetune.py (fine-tuned out of fold by session); robertains = the "
                         "same fine-tuning in-sample for sessions 1-4 (the literature's leak, a control); c0xta = "
                         "the fused utterance vector of C0x (t a) out of fold by session (erc_c0x.py --merge_emb; "
                         "it already holds the audio, so use it with --audio none)")
    ap.add_argument("--audio", default="wavlm", choices=["wavlm", "wavlmft", "none"],
                    help="wavlmft = erc_audio_finetune.py (fine-tuned out of fold by session)")
    ap.add_argument("--visual", default="none", choices=["none", "face"],
                    help="ours: face = erc_iemocap_faces.py (speaker's and listener's face)")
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
    ap.add_argument("--tag", default="", help="suffix of the run folder, e.g. _w5")
    ap.add_argument("--out_root", default="runs/erc")
    ap.add_argument("--test", action="store_true",
                    help="evaluate the test split (after the freeze): ours = session 5, lit = the files' test ids")
    ap.add_argument("--features", default="ours", choices=["ours", "lit"],
                    help="ours = erc_iemocap_features.py; lit = the MMGCN / M3Net pickles (erc_lit_data.py)")
    ap.add_argument("--dataset", default="iemocap", choices=["iemocap", "meld"], help="lit only; ours is IEMOCAP")
    ap.add_argument("--lit_dir", default="/mnt/project/perun2601420/erc_data/lit_features/m3net")
    ap.add_argument("--lit_text", default="r1", choices=["r1", "rmean"], help="RoBERTa layer 1, or the mean of the 4")
    ap.add_argument("--lit_audio", default="opensmile", choices=["opensmile", "wavlm"],
                    help="lit, IEMOCAP: the files' openSMILE audio, or our WavLM layer --wavlm_layer "
                         "(runs go to <dataset>_litwavlm<layer>_<dataset>)")
    ap.add_argument("--mods", nargs="+", default=None, choices=["t", "a", "v"],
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
        require(a.dataset == "iemocap", "our features exist for IEMOCAP only")
        cls = CLASSES[a.setup]
        df = pd.read_csv(a.utts, keep_default_na=False)
        df["y"] = df[a.setup].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
        df["split"] = np.where(df.session == 5, "test", "train")
        ids0 = df.utt_id.to_numpy()
        mods = a.mods or [m for m, on in (("t", a.text != "none"), ("a", a.audio != "none"),
                                          ("v", a.visual != "none")) if on]
        require("v" not in mods or a.visual == "face", "visual features need --visual face")
        feats = {}
        if "t" in mods:
            feats["t"] = load_feat(Path(a.feat_dir) / f"feat_{a.text}.h5", ids0)
        if "a" in mods:
            feats["a"] = (load_feat(Path(a.feat_dir) / "feat_wavlmft.h5", ids0) if a.audio == "wavlmft" else
                          load_feat(Path(a.feat_dir) / "feat_wavlm.h5", ids0, layer=a.wavlm_layer))
        if "v" in mods:
            feats["v"] = load_feat(Path(a.feat_dir) / "feat_face.h5", ids0)
        tag_data = f"iemocap_ours_{a.text}" + ((f"_wavlm{a.wavlm_layer}" if a.audio == "wavlm" else f"_{a.audio}")
                                                      if "a" in mods else "") + ("_face" if "v" in mods else "")
    require(len(feats) > 0, "at least one modality")
    ids = df.utt_id.to_numpy()
    mods = list(feats)
    mod0 = mods[0]
    in_dims = {m: x.shape[1] for m, x in feats.items()}
    hp = {k: getattr(a, k) for k in ["hidden", "layers", "dropout", "feat_dropout", "lr", "weight_decay",
                                       "batch", "epochs", "patience", "target", "msg", "shift_aux",
                                       "class_weight", "pre_gru"]}
    dialogs = make_dialogues(df, feats, cls, a.approach, a.window)
    n_edges = sum(int(d[et].edge_index.shape[1]) for d in dialogs for et in d.edge_types)
    print(f"{a.approach} {tag_data}: {len(dialogs)} dialogues, {int((df.y >= 0).sum())} targets, classes {cls}, "
          f"modalities {in_dims}, {n_edges} edges in all, window {a.window}, device {device}")
    print("hp", json.dumps(hp))

    # folds: (train dialogues, evaluated dialogues, fold name, epoch-choosing dialogues or None)
    if a.features == "lit":
        by = {s: [d for d in dialogs if d.split == s] for s in ("train", "valid", "test")}
        print("split (dialogues):", {s: len(v) for s, v in by.items()})
        folds = [(by["train"], by["test" if a.test else "valid"], "test" if a.test else "valid", by["valid"])]
    elif a.test:
        folds = [([d for d in dialogs if d.session < 5], [d for d in dialogs if d.session == 5], 5, None)]
    else:
        folds = [([d for d in dialogs if d.session not in (s, 5)], [d for d in dialogs if d.session == s], s, None)
                 for s in (1, 2, 3, 4)]
    setup_name = a.setup if a.features == "ours" else a.dataset
    out_dir = (Path(a.out_root) / (f"{tag_data}_{setup_name}" + ("_test" if a.test else "")) /
               f"{a.approach}{a.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    y_all = df.y
    soft_all = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in df.soft], dtype=np.float32)

    summary = {"approach": a.approach, "data": tag_data, "classes": cls, "args": vars(a), "seeds": {}}
    probs = []
    for seed in a.seeds:
        t0 = time.time()
        parts, eps = [], []
        for k, (train, evals, held, val) in enumerate(folds):
            p, rows, ep = run_fold(train, evals, in_dims, len(cls), hp, a.approach, seed * 100 + k + 1,
                                   device, mod0, mod0, val=val)
            parts.append(pd.DataFrame(p, columns=[f"p_{c}" for c in cls]).assign(row=rows, fold=held))
            eps.append(ep)
        res = pd.concat(parts).sort_values("row").reset_index(drop=True)
        res.insert(0, "utt_id", ids[res.row])
        res.insert(1, "session", df.session.to_numpy()[res.row])
        res.insert(2, "y", y_all.to_numpy()[res.row].astype(int))
        pm = res[[f"p_{c}" for c in cls]].to_numpy()
        m = metrics(pm, res.y.to_numpy(), soft_all[res.row])
        summary["seeds"][seed] = {**m, "epochs": eps}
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
