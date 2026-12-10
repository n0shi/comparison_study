"""ERC, our IEMOCAP track: what the models cost and what the graph looks at.

Runs on the test predictions and weights of cluster/erc_exist_graphs.slurm
(folders <A>_x5 in runs/erc/iemocap_ours_robertaft_wavlm17_six_test, weights
model_seed<s>_fold5.pt). Writes aggregates only (no text, no audio) to
outputs/erc/explain/.

  --cost       per approach: parameters, training seconds per run, peak GPU
               memory, inference time per dialogue, test wF1 of the 5-seed
               ensemble and its gain over C1 per training minute
  --errors     confusion matrices (C1, W2, C5) and where W2 fixes or breaks
               C1's predictions: by utterance length in words, by position in
               the dialogue, and by emotion shift
  --attention  W2's GATv2 attention (mean over heads), per relation: mean
               weight by distance, and the attention-weighted share of
               neighbours with the target's own label against the plain share
               (does the graph look at neighbours that share the emotion?)
  --ablate     W2's test wF1 with one relation's edges removed at inference
               (no retraining): which part of the structure the model uses
  --compare A B  where run folder A changes run folder B's predictions (seed
               ensembles on the same test utterances): accuracy of each, fixed
               and broken, by utterance length, position and emotion shift;
               confusion matrices (e.g. the contextual text against the
               per-utterance text) -> compare_<A>_vs_<B>.csv

Usage (GPU node or CPU for --cost / --errors):
    python src/erc_explain.py --cost --errors --attention --ablate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from common import require, setup_stdout
from erc_train import CLASSES, load_feat, make_dialogues, make_model

RUNS = "runs/erc/iemocap_ours_robertaft_wavlm17_six_test"
LF = chr(10)


def ensemble(folder: Path) -> pd.DataFrame:
    fs = sorted(folder.glob("seed*.csv"))
    require(len(fs) > 0, f"{folder} has seed files")
    ds = [pd.read_csv(f) for f in fs]
    pc = [c for c in ds[0].columns if c.startswith("p_")]
    out = ds[0][["utt_id", "y"]].copy()
    out[pc] = np.mean([d[pc].to_numpy() for d in ds], 0)
    out.attrs["n"] = len(fs)
    return out


def wf1(e: pd.DataFrame) -> float:
    pc = [c for c in e.columns if c.startswith("p_")]
    return float(f1_score(e.y, e[pc].to_numpy().argmax(1), average="weighted"))


def cost(a, out: Path) -> None:
    rows = []
    c1 = wf1(ensemble(Path(a.runs) / "C1_x5"))
    for A in a.approaches:
        f = Path(a.runs) / f"{A}_x5"
        if not (f / "summary.json").is_file():
            print(f"skip {A}: no {f}/summary.json")
            continue
        s = json.loads((f / "summary.json").read_text(encoding="utf-8"))
        cs = [c for v in s["seeds"].values() for c in v.get("cost", [])]
        require(len(cs) > 0, f"{A}: cost logged")
        w = wf1(ensemble(f))
        tr = float(np.mean([c["train_s"] for c in cs]))
        rows.append(dict(approach=A, params=cs[0]["params"], train_s=round(tr, 1),
                         peak_mb=max(c["peak_mb"] or 0 for c in cs),
                         infer_ms_per_dialogue=round(float(np.mean([c["infer_ms_per_dialogue"] for c in cs])), 2),
                         wF1=round(100 * w, 1), gain_vs_C1=round(100 * (w - c1), 1),
                         gain_per_train_min=round(100 * (w - c1) / max(tr / 60, 1e-9), 2)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(out / "cost.csv", index=False, lineterminator=LF)


def errors(a, df: pd.DataFrame, cls: list[str], out: Path) -> None:
    ens = {A: ensemble(Path(a.runs) / f"{A}_tuned") for A in ("C1", "W2", "C5")}
    pc = [f"p_{c}" for c in cls]
    base = ens["C1"].merge(df[["utt_id", "text", "turn", "dialog", "speaker"]], on="utt_id")
    for A, e in ens.items():
        cm = confusion_matrix(e.y, e[pc].to_numpy().argmax(1), labels=range(len(cls)))
        pd.DataFrame(cm, index=[f"true_{c}" for c in cls], columns=[f"pred_{c}" for c in cls]).to_csv(
            out / f"confusion_{A}.csv", lineterminator=LF)
        print(f"confusion {A} (rows true {cls}):{LF}{cm}")
    y = base.y.to_numpy()
    p1 = base[pc].to_numpy().argmax(1)
    pw = ens["W2"].set_index("utt_id").loc[base.utt_id, pc].to_numpy().argmax(1)
    words = base.text.str.split().str.len().to_numpy()
    full = df.sort_values(["dialog", "turn"])
    pos = full.groupby("dialog").cumcount().reindex(full.index)
    rel = (pos / full.groupby("dialog").turn.transform("count")).rename("rel")
    base = base.merge(rel.to_frame().assign(utt_id=full.utt_id), on="utt_id")
    # shift: label differs from the same speaker's previous labelled utterance
    lab = df[df.y >= 0].sort_values(["dialog", "turn"])
    prev = lab.groupby(["dialog", "speaker"]).y.shift(1)
    shift = pd.Series(np.where(prev.isna(), -1, (lab.y != prev).astype(int)), index=lab.utt_id)
    base["shift"] = shift.reindex(base.utt_id).to_numpy()
    groups = {"words <= 3": words <= 3, "words 4-10": (words >= 4) & (words <= 10), "words > 10": words > 10,
              "first third": base.rel < 1 / 3, "middle third": (base.rel >= 1 / 3) & (base.rel < 2 / 3),
              "last third": base.rel >= 2 / 3, "no shift": base["shift"] == 0, "shift": base["shift"] == 1}
    rows = []
    for g, mk in groups.items():
        mk = np.asarray(mk)
        rows.append(dict(group=g, share=round(float(mk.mean()), 3), n=int(mk.sum()),
                         acc_C1=round(float((p1[mk] == y[mk]).mean()), 3), acc_W2=round(float((pw[mk] == y[mk]).mean()), 3),
                         fixed_by_W2=int(((p1 != y) & (pw == y) & mk).sum()), broken_by_W2=int(((p1 == y) & (pw != y) & mk).sum())))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(out / "where_w2_helps.csv", index=False, lineterminator=LF)


def groups_of(df: pd.DataFrame, utts: pd.Series) -> dict:
    """masks over utts: length in words, third of the dialogue, emotion shift (as errors())."""
    base = pd.DataFrame({"utt_id": utts}).merge(df[["utt_id", "text", "turn", "dialog", "speaker"]], on="utt_id")
    words = base.text.str.split().str.len().to_numpy()
    full = df.sort_values(["dialog", "turn"])
    pos = full.groupby("dialog").cumcount()
    rel = (pos / full.groupby("dialog").turn.transform("count"))
    base = base.merge(pd.DataFrame({"utt_id": full.utt_id, "rel": rel}), on="utt_id")
    lab = df[df.y >= 0].sort_values(["dialog", "turn"])
    prev = lab.groupby(["dialog", "speaker"]).y.shift(1)
    shift = pd.Series(np.where(prev.isna(), -1, (lab.y != prev).astype(int)), index=lab.utt_id)
    sh = shift.reindex(base.utt_id).to_numpy()
    return {"all": np.ones(len(base), bool), "words <= 3": words <= 3, "words 4-10": (words >= 4) & (words <= 10),
            "words > 10": words > 10, "first third": base.rel.to_numpy() < 1 / 3,
            "middle third": (base.rel.to_numpy() >= 1 / 3) & (base.rel.to_numpy() < 2 / 3),
            "last third": base.rel.to_numpy() >= 2 / 3, "no shift": sh == 0, "shift": sh == 1}


def compare(a, df, cls, out: Path) -> None:
    A, B = (Path(x) for x in a.compare)
    ea, eb = ensemble(A), ensemble(B)
    require((ea.utt_id.to_numpy() == eb.utt_id.to_numpy()).all(), "the two runs score the same utterances")
    pc = [f"p_{c}" for c in cls]
    y, pa, pb = ea.y.to_numpy(), ea[pc].to_numpy().argmax(1), eb[pc].to_numpy().argmax(1)
    rows = []
    for g, mk in groups_of(df, ea.utt_id).items():
        rows.append(dict(group=g, n=int(mk.sum()), share=round(float(mk.mean()), 3),
                         acc_B=round(float((pb[mk] == y[mk]).mean()), 3), acc_A=round(float((pa[mk] == y[mk]).mean()), 3),
                         fixed_by_A=int(((pb != y) & (pa == y) & mk).sum()), broken_by_A=int(((pb == y) & (pa != y) & mk).sum()),
                         wF1_B=round(100 * float(f1_score(y[mk], pb[mk], average="weighted")), 1),
                         wF1_A=round(100 * float(f1_score(y[mk], pa[mk], average="weighted")), 1)))
    t = pd.DataFrame(rows)
    name = f"{A.parent.name}-{A.name}_vs_{B.parent.name}-{B.name}"
    print(f"A = {A}{LF}B = {B}{LF}{t.to_string(index=False)}")
    t.to_csv(out / f"compare_{name}.csv", index=False, lineterminator=LF)
    for tag, p in (("A", pa), ("B", pb)):
        cm = confusion_matrix(y, p, labels=range(len(cls)))
        pd.DataFrame(cm, index=[f"true_{c}" for c in cls], columns=[f"pred_{c}" for c in cls]).to_csv(
            out / f"compare_{name}_confusion_{tag}.csv", lineterminator=LF)
    per = pd.DataFrame({"class": cls, "recall_B": [round(float((pb[y == i] == i).mean()), 3) for i in range(len(cls))],
                        "recall_A": [round(float((pa[y == i] == i).mean()), 3) for i in range(len(cls))]})
    print(per.to_string(index=False))
    per.to_csv(out / f"compare_{name}_recall.csv", index=False, lineterminator=LF)


def setup_model(a, df, cls, A="W2"):
    import torch
    f = Path(a.runs) / f"{A}_x5"
    s = json.loads((f / "summary.json").read_text(encoding="utf-8"))
    ar = s["args"]
    ids = df.utt_id.to_numpy()
    feats = {"t": load_feat(Path(a.feat_dir) / f"feat_{ar['text']}.h5", ids),
             "a": load_feat(Path(a.feat_dir) / "feat_wavlm.h5", ids, layer=ar["wavlm_layer"])}
    dialogs = [d for d in make_dialogues(df, feats, cls, A, ar["window"]) if d.session == 5]
    hp = {k: ar[k] for k in ["hidden", "layers", "dropout", "feat_dropout", "lr", "weight_decay", "batch", "epochs",
                             "patience", "target", "msg", "shift_aux", "class_weight", "pre_gru"]}
    in_dims = {m: x.shape[1] for m, x in feats.items()}
    models = []
    for seed in s["seeds"]:
        p = f / f"model_seed{seed}_fold5.pt"
        require(p.is_file(), f"{p} exists (run with --save_models)")
        mdl = make_model(in_dims, len(cls), hp, A)
        mdl.load_state_dict(torch.load(p, map_location="cpu"))
        models.append(mdl.eval())
    return dialogs, models


def ablate(a, df, cls, out: Path) -> None:
    import torch
    from torch_geometric.loader import DataLoader
    dialogs, models = setup_model(a, df, cls)
    rels = sorted({et[1] for d in dialogs for et in d.edge_types})

    def score(data):
        ps, ys = [], []
        with torch.no_grad():
            for b in DataLoader(data, batch_size=32):
                p = np.mean([torch.softmax(m(b), -1).numpy() for m in models], 0)
                y = b["t"].y.numpy()
                ps.append(p[y >= 0])
                ys.append(y[y >= 0])
        return float(f1_score(np.concatenate(ys), np.concatenate(ps).argmax(1), average="weighted"))

    full = score(dialogs)
    rows = [dict(removed="nothing", wF1=round(100 * full, 2), change=0.0)]
    for r in rels + ["future (self_fut, other_fut)", "other speaker (other_*)", "all context"]:
        drop = {"future (self_fut, other_fut)": {"self_fut", "other_fut"},
                "other speaker (other_*)": {"other_past", "other_fut"},
                "all context": {"self_past", "self_fut", "other_past", "other_fut"}}.get(r, {r})
        cut = []
        for d in dialogs:
            d = d.clone()
            for et in d.edge_types:
                if et[1] in drop:
                    d[et].edge_index = torch.zeros(2, 0, dtype=torch.long)
                    d[et].edge_attr = torch.zeros(0, 1)
            cut.append(d)
        w = score(cut)
        rows.append(dict(removed=r, wF1=round(100 * w, 2), change=round(100 * (w - full), 2)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(out / "w2_edge_ablation.csv", index=False, lineterminator=LF)


def attention(a, df, cls, out: Path) -> None:
    import torch
    from torch_geometric.loader import DataLoader
    dialogs, models = setup_model(a, df, cls)
    rows = []
    for mdl in models:
        conv = mdl.convs[0]
        for b in DataLoader(dialogs, batch_size=16):
            with torch.no_grad():
                h = {m: mdl.norm_in[m](mdl.inp[m](b[m].x) + mdl.spk(b[m].spk)) for m in ("t", "a")}
                y = b["t"].y
                for et in b.edge_types:
                    src, rel, dst = et
                    if rel == "same" or b[et].edge_index.shape[1] == 0:
                        continue
                    gat = conv.convs[et].gat
                    _, (ei, alpha) = gat(h[src], b[et].edge_index, edge_attr=b[et].edge_attr,
                                         return_attention_weights=True)
                    alpha = alpha.mean(1).numpy()
                    j, i = ei.numpy()
                    dist = np.abs(i - j)   # within a batch the node indices of one dialogue are contiguous
                    same = (y[j] == y[i]).numpy() & (y[i] >= 0).numpy() & (y[j] >= 0).numpy()
                    known = ((y[i] >= 0) & (y[j] >= 0)).numpy()
                    rows.append(pd.DataFrame(dict(mod=src, rel=rel, dst=i, dist=dist, alpha=alpha,
                                                  same=same, known=known)))
    t = pd.concat(rows)
    by_dist = t.assign(dist=np.minimum(t.dist, 10)).groupby(["rel", "dist"]).alpha.mean().unstack(0).round(4)
    print(f"mean attention by distance (10 = 10 or more):{LF}{by_dist}")
    by_dist.to_csv(out / "w2_attention_by_distance.csv", lineterminator=LF)
    k = t[t.known]
    g = k.groupby(["mod", "rel", "dst"])
    per = pd.DataFrame({"weighted_same": g.apply(lambda x: float((x.alpha * x.same).sum() / max(x.alpha.sum(), 1e-9))),
                        "plain_same": g.same.mean(), "n": g.size()})
    per = per[per.n >= 2]
    summ = per.groupby(level=["mod", "rel"])[["weighted_same", "plain_same"]].mean().round(4)
    summ["lift"] = (summ.weighted_same - summ.plain_same).round(4)
    print(f"share of attention on neighbours with the target's label, against their plain share:{LF}{summ}")
    summ.to_csv(out / "w2_attention_same_label.csv", lineterminator=LF)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--approaches", nargs="+",
                    default=["C1", "C2", "C3", "C5", "W2", "W1", "W4", "W5", "B1", "B1N", "B4"])
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--attention", action="store_true")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out", default="outputs/erc/explain")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cls = CLASSES["six"]
    df = pd.read_csv(a.utts, keep_default_na=False)
    df["y"] = df["six"].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
    df["split"] = np.where(df.session == 5, "test", "train")
    if a.cost:
        cost(a, out)
    if a.errors:
        errors(a, df, cls, out)
    if a.ablate:
        ablate(a, df, cls, out)
    if a.attention:
        attention(a, df, cls, out)
    if a.compare:
        compare(a, df, cls, out)


if __name__ == "__main__":
    main()
