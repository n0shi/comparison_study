"""ERC extension: M3Net (Chen et al., CVPR 2023) under our protocol and controls.

Runs the authors' own model code (github.com/feiyuchen7/M3NET, cloned on the
cluster to --m3net_dir; it has no licence, so it is imported from there and
never copied into this repository) with their README's settings, on the same
literature features as erc_train.py --features lit. Their pickles are read
with our SafeUnpickler, not with their dataloader.

M3Net = per-modality input layers, a 2-layer BiGRU over the dialogue on the
text, then a hypergraph (one hyperedge per modality spanning the whole
dialogue, one per utterance joining its three modalities) beside a gated
"high-frequency" GNN over every pair of the dialogue within a modality.

Protocols:
  paper  theirs: train on train + valid (no validation split), evaluate the
         test split after every epoch, report the epoch with the best test
         weighted F1 (train.py: best_fscore < test_fscore, max(all_fscore))
  ours   train on train, choose the epoch on valid weighted F1, evaluate the
         test split at that epoch; the test curve is kept in the json only to
         measure how optimistic "paper" is

Variants (where does M3Net's context come from?):
  full   as published
  nogru  the BiGRU runs on every utterance alone (same weights; no sequence)
  noctx  the graph sees every utterance as its own dialogue (no hyperedge or
         edge between utterances; the cross-modal ones stay)
  none   both: M3Net without any dialogue context (its C1)

Output: one seed per call, runs/erc/<dataset>_lit_<dataset>_test/M3Net[...]/
seed<s>.csv (utt_id, session, y, p_<class>, rows as erc_train.py) and
seed<s>.json (settings, per-epoch valid / test weighted F1, chosen epoch);
with "ours" also the valid predictions at the chosen epoch in
runs/erc/<dataset>_lit_<dataset>/M3Net[...]/. erc_report.py reads them next to
C1_rep, C5 and W2.

--features ours (IEMOCAP, protocol ours): our track's features (fine-tuned
text as all four "RoBERTa layers", WavLM layer 17, the faces or zeros with
--visual zeros); session 5 = test, 10 % of the dialogues of sessions 1-4
choose the epoch; utterances without a six-class label are context only.
Output: runs/erc/iemocap_ours_robertaft_wavlm17_six_test/M3Net[_variant]_face|_noface,
next to our W2 / C5 test runs.

--audio wavlm (IEMOCAP): our WavLM layer in place of openSMILE, as
erc_train.py --lit_audio wavlm; runs go to iemocap_litwavlm<layer>_iemocap[_test].

Usage (cluster, GPU):
    python src/erc_m3net.py --dataset iemocap --protocol ours --variant full --seed 0
    python src/erc_m3net.py --dataset meld --protocol paper --variant full --seed 0 --epochs 2   # smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import require, setup_stdout
from erc_lit_data import LIT_CLASSES
from erc_lit_inspect import safe_load

LF = chr(10)
# README commands
SETTINGS = {"iemocap": dict(dropout=0.5, epochs=80, num_K=4, D_g=512, n_speakers=2, D_audio=1582),
            "meld": dict(dropout=0.4, epochs=15, num_K=3, D_g=1024, n_speakers=9, D_audio=300)}
COMMON = dict(lr=1e-4, l2=3e-5, batch=16, num_L=3, graph_h=512, D_visual=342)
# train.py: IEMOCAP class weights (NLLLoss); MELD uses their FocalLoss
IEMOCAP_W = [1 / 0.086747, 1 / 0.144406, 1 / 0.227883, 1 / 0.160585, 1 / 0.127711, 1 / 0.252668]


def stub_modules() -> None:
    """their imports that our environment (PyG 2.8) lacks: ipdb (unused), torch_scatter.scatter_add,
    and topk_pool.topk (moved to pool.select.topk; imported, unused)."""
    sys.modules.setdefault("ipdb", types.ModuleType("ipdb"))
    import torch_geometric.nn.pool.topk_pool as tp
    if not hasattr(tp, "topk"):
        from torch_geometric.nn.pool.select.topk import topk
        tp.topk = topk
    if "torch_scatter" not in sys.modules:
        from torch_geometric.utils import scatter
        ts = types.ModuleType("torch_scatter")
        ts.scatter_add = lambda src, index, dim=0, dim_size=None: scatter(src, index, dim=dim, dim_size=dim_size,
                                                                          reduce="sum")
        sys.modules["torch_scatter"] = ts


def load_dialogues(dataset: str, lit_dir: Path) -> tuple[dict, dict]:
    """per dialogue: r1..r4, audio, visual, speaker one-hot, labels, utt ids; and the split of each dialogue."""
    if dataset == "iemocap":
        ids, spk, lab, _, aud, vis, _, tr_all, te = safe_load(lit_dir / "IEMOCAP_features.pkl")
        _, _, r1, r2, r3, r4, _, tr, te_r, va = safe_load(lit_dir / "iemocap_features_roberta.pkl")
        require(set(tr) | set(va) == set(tr_all) and set(te) == set(te_r), "the IEMOCAP files share the split")
        spk_oh = {d: np.array([[1, 0] if s == "M" else [0, 1] for s in spk[d]], np.float32) for d in ids}
        utt = {d: list(ids[d]) for d in ids}
        order = {"paper_train": list(tr_all), "train": list(tr), "valid": list(va), "test": list(te)}
    else:
        ids, spk, lab, _, aud, vis, _, tr_all, te, _ = safe_load(lit_dir / "MELD_features_raw1.pkl")
        _, _, _, r1, r2, r3, r4, _, tr, te_r, va = safe_load(lit_dir / "meld_features_roberta.pkl")
        require(set(tr) | set(va) == set(tr_all) and set(te) == set(te_r), "the MELD files share the split")
        tr_all, te = list(tr_all), list(te)
        spk_oh = {d: np.asarray(spk[d], np.float32) for d in tr_all + te}
        utt = {d: [f"{d}_{u}" for u in ids[d]] for d in tr_all + te}
        order = {"paper_train": list(tr_all), "train": list(tr), "valid": list(va), "test": list(te)}
    f32 = lambda x: np.asarray(x, np.float32)
    dia = {d: dict(r=[f32(r[d]) for r in (r1, r2, r3, r4)], a=f32(aud[d]), v=f32(vis[d]), spk=spk_oh[d],
                   y=np.asarray(lab[d], np.int64), utt=utt[d]) for d in utt}
    return dia, order


OURS = ["neu", "hap", "sad", "ang", "exc", "fru"]     # erc_train.py's six-class order


def load_ours(a) -> tuple[dict, dict, dict, pd.DataFrame]:
    """our IEMOCAP track: fine-tuned text (repeated as M3Net's four RoBERTa layers), WavLM layer 17 and the
    faces (or zeros); labels in the literature's class order so that M3Net's class weights apply, -100 for
    utterances without a six-class label (context only; NLLLoss ignores them). Split: session 5 = test, 10 %
    of the dialogues of sessions 1-4 (drawn by seed) choose the epoch, the rest train."""
    import h5py
    df = pd.read_csv(a.utts, keep_default_na=False)

    def h5(name, layer=None):
        with h5py.File(Path(a.feat_dir) / name, "r") as h:
            require([s.decode() for s in h["utt_id"][:]] == df.utt_id.tolist(), f"{name} rows follow the table")
            return (h["x"][:, layer] if layer is not None else h["x"][:]).astype(np.float32)
    t, au = h5("feat_robertaft.h5"), h5("feat_wavlm.h5", a.wavlm_layer)
    v = h5("feat_face.h5") if a.visual == "face" else np.zeros((len(df), COMMON["D_visual"]), np.float32)
    lit = LIT_CLASSES["iemocap"]
    y = df.six.map({c: i for i, c in enumerate(lit)}).fillna(-100).astype(int).to_numpy()
    dia = {}
    for d, g in df.groupby("dialog", sort=True):
        g = g.sort_values("turn")
        ix = g.index.to_numpy()
        dia[d] = dict(r=[t[ix]] * 4, a=au[ix], v=v[ix], y=y[ix].astype(np.int64), utt=g.utt_id.tolist(),
                      spk=np.array([[1, 0] if s == "M" else [0, 1] for s in g.gender], np.float32))
    sess = df.groupby("dialog").session.first()
    dev = sorted(sess[sess < 5].index)
    rng = np.random.default_rng(a.seed * 100 + 1)
    val = set(rng.permutation(dev)[:max(2, int(round(0.1 * len(dev))))])
    order = {"train": [d for d in dev if d not in val], "valid": sorted(val), "test": sorted(sess[sess == 5].index)}
    order["paper_train"] = dev
    return dia, order, dict(zip(df.utt_id, df.session)), df


def collate(dia: dict, keys: list, device):
    """their collate_fn: (seq, batch, dim) padded tensors, umask (batch, seq), labels (batch, seq)."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    T = lambda xs: pad_sequence([torch.from_numpy(x) for x in xs]).to(device)
    rs = [T([dia[k]["r"][j] for k in keys]) for j in range(4)]
    vis, aud, spk = T([dia[k]["v"] for k in keys]), T([dia[k]["a"] for k in keys]), T([dia[k]["spk"] for k in keys])
    umask = pad_sequence([torch.ones(len(dia[k]["y"])) for k in keys], batch_first=True).to(device)
    lab = pad_sequence([torch.from_numpy(dia[k]["y"]) for k in keys], batch_first=True).to(device)
    lengths = [len(dia[k]["y"]) for k in keys]
    return rs, vis, aud, spk, umask, lab, lengths


def seed_everything(seed: int) -> None:
    """train.py reseeds at the start of every train / eval pass."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build(dataset: str, variant: str, device, d_audio: int | None = None, d_visual: int | None = None,
          big: bool = False):
    import torch
    from torch import nn
    from model import FocalLoss, Model
    s = SETTINGS[dataset]
    model = Model("GRU", 1024, s["D_g"], 150, 100, 100, 100, COMMON["graph_h"], n_speakers=s["n_speakers"],
                  max_seq_len=200, window_past=10, window_future=10, n_classes=len(LIT_CLASSES[dataset]),
                  dropout=s["dropout"], graph_type="hyper", graph_construct="direct", use_residue=False,
                  D_m_v=d_visual or COMMON["D_visual"], D_m_a=d_audio or s["D_audio"], modals="avl", att_type="concat_DHT",
                  av_using_lstm=False, dataset=dataset.upper(), use_speaker=True, use_modal=False, norm="BN",
                  num_L=COMMON["num_L"], num_K=s["num_K"])

    # PyG 1.x checked x_j against size[0] and x_i against size[1] whatever the flow; PyG 2.x follows the
    # flow. Their HypergraphConv switches to target_to_source for its second (edge -> node) propagate
    # with size=(edges, nodes) in 1.x terms: swap it there so 2.x reads the same sizes.
    for mod in model.modules():
        if type(mod).__name__ == "HypergraphConv":
            def propagate(edge_index, size=None, _orig=mod.propagate, _mod=mod, **kw):
                if size is not None and _mod.flow == "target_to_source":
                    size = (size[1], size[0])
                return _orig(edge_index, size=size, **kw)
            mod.propagate = propagate

    if big:
        # HyperGCN holds one learned weight per hyperedge (1000) and per incidence (5200) of a batch, initialised
        # to 1: enough for the literature's files (labelled turns only), not for our track, whose dialogues keep
        # every turn as context (16 dialogues can exceed 1000 hyperedges). Larger vectors of ones; only the
        # first entries a batch indexes are used, as before.
        model.graph_model.hyperedge_weight = nn.Parameter(torch.ones(20000))
        model.graph_model.EW_weight = nn.Parameter(torch.ones(60000))

    if variant in ("nogru", "none"):
        class PerUtterance(nn.Module):
            """the same GRU on sequences of length 1: a gated per-utterance layer, no context."""
            def __init__(self, gru):
                super().__init__()
                self.gru = gru

            def forward(self, x):
                n, b, d = x.shape
                out, h = self.gru(x.reshape(1, n * b, d))
                return out.reshape(n, b, -1), h
        model.gru_l = PerUtterance(model.gru_l)

    if variant in ("noctx", "none"):
        g = model.graph_model
        g.hyperedge_weight = nn.Parameter(torch.ones(20000))   # 4 hyperedges per utterance instead of len + 3 per dialogue
        orig = g.forward

        def forward(a, v, l, dia_len, qmask, epoch):
            q = torch.cat([qmask[:x, i, :] for i, x in enumerate(dia_len)], 0)
            return orig(a, v, l, [1] * q.shape[0], q.unsqueeze(0), epoch)
        g.forward = forward

    model.to(device)
    if dataset == "meld":
        loss_fn = FocalLoss()
    else:
        loss_fn = nn.NLLLoss(torch.tensor(IEMOCAP_W, dtype=torch.float32, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=COMMON["lr"], weight_decay=COMMON["l2"])
    return model, loss_fn, opt


def run_pass(model, loss_fn, dia, keys, seed, device, opt=None, shuffle=False, epoch=0):
    """one pass as train_or_eval_graph_model: returns probabilities in the order of keys' utterances."""
    import torch
    seed_everything(seed)
    model.train(opt is not None)
    if shuffle:   # MELD's SubsetRandomSampler (after the reseed, as in train.py)
        keys = [keys[i] for i in torch.randperm(len(keys)).tolist()]
    out = {}
    for i in range(0, len(keys), COMMON["batch"]):
        kb = keys[i:i + COMMON["batch"]]
        rs, vis, aud, spk, umask, lab, lengths = collate(dia, kb, device)
        with torch.set_grad_enabled(opt is not None):
            log_prob = model(rs, spk, umask, lengths, aud, vis, epoch)[0]
            y = torch.cat([lab[j][:lengths[j]] for j in range(len(kb))])
            if opt is not None:
                opt.zero_grad()
                loss_fn(log_prob, y).backward()
                opt.step()
        p = log_prob.detach().exp().cpu().numpy()
        k0 = 0
        for k, n in zip(kb, lengths):
            out[k] = p[k0:k0 + n]
            k0 += n
    return out


def wf1(probs: dict, dia: dict, keys: list) -> float:
    y = np.concatenate([dia[k]["y"] for k in keys])
    p = np.concatenate([probs[k] for k in keys]).argmax(1)
    ok = y >= 0                                          # our track: context-only utterances carry -100
    return float(f1_score(y[ok], p[ok], average="weighted"))


def write(probs: dict, dia: dict, keys: list, cls: list, path: Path, session: dict) -> None:
    rows = [dict(utt_id=u, session=session.get(u, -1), y=int(dia[k]["y"][j]),
                 **{f"p_{c}": float(probs[k][j, ci]) for ci, c in enumerate(cls)})
            for k in sorted(keys) for j, u in enumerate(dia[k]["utt"])]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f", lineterminator=LF)


def write_ours(probs: dict, dia: dict, keys: list, df: pd.DataFrame, path: Path) -> None:
    lit = LIT_CLASSES["iemocap"]
    where = {u: (k, j) for k in keys for j, u in enumerate(dia[k]["utt"])}
    rows = []
    for u, sess, lab in zip(df.utt_id, df.session, df.six):
        if u in where and lab in OURS:
            k, j = where[u]
            rows.append(dict(utt_id=u, session=int(sess), y=OURS.index(lab),
                             **{f"p_{c}": float(probs[k][j, lit.index(c)]) for c in OURS}))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f", lineterminator=LF)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SETTINGS))
    ap.add_argument("--protocol", required=True, choices=["paper", "ours"])
    ap.add_argument("--variant", default="full", choices=["full", "nogru", "noctx", "none"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: the README's (IEMOCAP 80, MELD 15)")
    ap.add_argument("--audio", default="opensmile", choices=["opensmile", "wavlm"],
                    help="IEMOCAP: the files' openSMILE, or our WavLM layer --wavlm_layer (as erc_train.py --lit_audio)")
    ap.add_argument("--wavlm_layer", type=int, default=17)
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--features", default="lit", choices=["lit", "ours"],
                    help="ours (IEMOCAP, protocol ours): fine-tuned text, WavLM --wavlm_layer, faces")
    ap.add_argument("--visual", default="face", choices=["face", "zeros"], help="ours: faces, or zeros")
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--m3net_dir", default="/mnt/project/perun2601420/erc_data/third_party/M3NET")
    ap.add_argument("--lit_dir", default="/mnt/project/perun2601420/erc_data/lit_features/m3net")
    ap.add_argument("--out_root", default="runs/erc")
    a = ap.parse_args()

    import torch
    require(torch.cuda.is_available(), "M3Net's code needs a GPU (it calls .cuda() itself)")
    device = torch.device("cuda")
    stub_modules()
    sys.path.insert(0, str(Path(a.m3net_dir).resolve()))

    df_ours = None
    if a.features == "ours":
        require(a.dataset == "iemocap" and a.protocol == "ours", "our features: IEMOCAP, protocol ours")
        dia, order, session, df_ours = load_ours(a)
        cls = LIT_CLASSES[a.dataset]
        tag_data = f"iemocap_ours_robertaft_wavlm{a.wavlm_layer}"
    else:
        dia, order = load_dialogues(a.dataset, Path(a.lit_dir))
        cls = LIT_CLASSES[a.dataset]
        tag_data = f"{a.dataset}_lit"
    if a.features == "lit" and a.audio == "wavlm":
        require(a.dataset == "iemocap", "our WavLM features exist for IEMOCAP only")
        import h5py
        with h5py.File(Path(a.feat_dir) / "feat_wavlm.h5", "r") as h:
            fid = [s.decode() for s in h["utt_id"][:]]
            x = h["x"][:, a.wavlm_layer].astype(np.float32)
        pos = dict(zip(fid, range(len(fid))))
        for d in dia.values():
            require(all(u in pos for u in d["utt"]), "feat_wavlm.h5 covers every utterance")
            d["a"] = x[[pos[u] for u in d["utt"]]]
        tag_data = f"{a.dataset}_litwavlm{a.wavlm_layer}"
    d_audio = next(iter(dia.values()))["a"].shape[1]
    d_visual = next(iter(dia.values()))["v"].shape[1]
    if a.features == "lit":
        session = {u: int(k[4]) for k in dia for u in dia[k]["utt"]} if a.dataset == "iemocap" else {}
    epochs = a.epochs or SETTINGS[a.dataset]["epochs"]
    train_keys = order["paper_train"] if a.protocol == "paper" else order["train"]
    name = ("M3Net" + ("paper" if a.protocol == "paper" else "") + ("" if a.variant == "full" else f"_{a.variant}")
            + ({"face": "_face", "zeros": "_noface"}[a.visual] if a.features == "ours" else ""))
    print(f"{name} {a.dataset} seed {a.seed}: train {len(train_keys)} dialogues, valid {len(order['valid'])}, "
          f"test {len(order['test'])}, {epochs} epochs", flush=True)

    seed_everything(a.seed)
    model, loss_fn, opt = build(a.dataset, a.variant, device, d_audio, d_visual, big=a.features == "ours")
    shuffle = a.dataset == "meld"
    hist, best, best_test, best_valid = [], None, None, None
    for e in range(epochs):
        t0 = time.time()
        run_pass(model, loss_fn, dia, train_keys, a.seed, device, opt=opt, shuffle=shuffle, epoch=e)
        p_test = run_pass(model, loss_fn, dia, order["test"], a.seed, device, epoch=e)
        f_test = wf1(p_test, dia, order["test"])
        if a.protocol == "ours":
            p_val = run_pass(model, loss_fn, dia, order["valid"], a.seed, device, epoch=e)
            f_val = wf1(p_val, dia, order["valid"])
            score = f_val
        else:
            f_val, score = None, f_test
        hist.append(dict(epoch=e + 1, valid_wF1=f_val, test_wF1=f_test))
        if best is None or score > hist[best]["valid_wF1" if a.protocol == "ours" else "test_wF1"]:
            best, best_test = e, p_test
            best_valid = p_val if a.protocol == "ours" else None
        print(f"epoch {e + 1}: valid {f_val if f_val is None else round(f_val, 4)} test {f_test:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)

    sel = hist[best]
    print(f"chosen epoch {sel['epoch']} ({'valid' if a.protocol == 'ours' else 'test'}): test wF1 {sel['test_wF1']:.4f}; "
          f"max test over epochs {max(h['test_wF1'] for h in hist):.4f}")
    test_dir = Path(a.out_root) / (f"{tag_data}_six_test" if a.features == "ours" else f"{tag_data}_{a.dataset}_test") / name
    if a.features == "ours":
        write_ours(best_test, dia, order["test"], df_ours, test_dir / f"seed{a.seed}.csv")
    else:
        write(best_test, dia, order["test"], cls, test_dir / f"seed{a.seed}.csv", session)
    if best_valid is not None and a.features == "lit":
        write(best_valid, dia, order["valid"], cls,
              Path(a.out_root) / f"{tag_data}_{a.dataset}" / name / f"seed{a.seed}.csv", session)
    info = dict(model="M3Net", code=a.m3net_dir, features=a.features, visual=a.visual, audio=a.audio, protocol=a.protocol, variant=a.variant, seed=a.seed,
                epochs=epochs, settings={**COMMON, **SETTINGS[a.dataset]}, chosen=sel, history=hist)
    (test_dir / f"seed{a.seed}.json").write_text(json.dumps(info, indent=1) + LF, encoding="utf-8")
    print(f"-> {test_dir}")


if __name__ == "__main__":
    main()
