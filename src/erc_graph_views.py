"""ERC: what the graphs look like, from the edges each test model uses.

Reads the records of `erc_train.py --views` (one jsonl per approach, written by
`erc_search.py --reuse --views`) and the utterance table (gold labels, speakers,
turn order). Aggregates only go to <out>/ (CSV and PNG; they may leave the
cluster); the per-dialogue drawings go to <out>/dialogues/ (one dialogue's
labels: they stay on the cluster). erc_results.md, "B3 on the dialogues, and
what the graphs look like: plan".

  context    W2, W3, W3rnd (the built edges, past direction: each pair once) and W4
             (the learned top-k per layer, text nodes, softmax-weighted, seeds
             averaged): links per turn, distance in turns, same speaker, and the
             share of linked pairs with the same gold emotion against all pairs
             within --window earlier turns (lift = share / baseline)
  hyper      W5: hyperedge sizes, label purity (majority share among labelled
             members) against the same hyperedges with labels shuffled within
             the dialogue
  neighbours B1 (kNN) and B3 (kept by the learned scorer): share with the turn's
             own emotion; B3 against the plain cosine's top-k of its own
             candidates; the cosine rank of what B3 keeps; the rank correlation
             of the learned score with the cosine; the scorer's weight share per
             part of the vector (audio, text)

Usage (Perun, package root):
    python src/erc_graph_views.py --dataset iemocap --views outputs/erc/views/iemocap
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout

UTTS = {"iemocap": ("outputs/erc/iemocap_utterances.csv", "six"), "meld": ("outputs/erc/meld_utterances.csv", "seven")}
EMO_COL = {"neu": "#9AA3B2", "hap": "#E8C547", "joy": "#E8C547", "exc": "#D9692A", "sad": "#2F5FA0",
           "ang": "#A32D2D", "fru": "#8C564B", "sur": "#2A9D8F", "fea": "#6B3FA0", "dis": "#4C7A2F",
           "neutral": "#9AA3B2", "surprise": "#2A9D8F", "anger": "#A32D2D", "sadness": "#2F5FA0",
           "disgust": "#4C7A2F", "fear": "#6B3FA0"}                 # MELD's names


def load(views: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(views.glob("*.jsonl")):
        name = f.stem.replace("_stuned", "")
        out[name] = pd.DataFrame([json.loads(l) for l in open(f, encoding="utf-8") if l.strip()])
    require(len(out) > 0, f"{views} holds view records")
    return out


def table(ds: str) -> pd.DataFrame:
    path, col = UTTS[ds]
    df = pd.read_csv(path, keep_default_na=False)
    df["lab"] = df[col].replace("", np.nan)
    df = df.sort_values(["dialog", "turn"]).copy()
    df["pos"] = df.groupby("dialog").cumcount()
    return df.sort_index()


def context_rows(name: str, r: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """(src row, dst row, weight) for one approach's context edges."""
    if name == "W4":
        e = r[(r.kind == "w4") & (r["mod"] == "t")]
        e = e.groupby(["layer", "src", "dst"], as_index=False).weight.mean()      # mean over seeds
        return e[["src", "dst", "weight", "layer"]].astype({"src": int, "dst": int})
    e = r[(r.kind == "graph") & r.rel.str.endswith("past")]
    return e.assign(weight=1.0, layer=0)[["src", "dst", "weight", "layer"]].astype({"src": int, "dst": int})


def context_stats(name: str, e: pd.DataFrame, df: pd.DataFrame, window: int) -> dict:
    pos, spk, lab, dia = df.pos.to_numpy(), df.speaker.to_numpy(), df.lab.to_numpy(), df.dialog.to_numpy()
    s, d, w = e.src.to_numpy(), e.dst.to_numpy(), e.weight.to_numpy()
    require((dia[s] == dia[d]).all(), f"{name}: edges stay in their dialogue")
    dist = pos[d] - pos[s]
    both = pd.notna(lab[s]) & pd.notna(lab[d])
    agree = (lab[s] == lab[d]) & both
    turns = len(np.unique(d))
    rec = {"approach": name, "edges": len(e), "links_per_turn": float(w.sum() / max(turns, 1)),
           "past_share": float(np.average(dist > 0, weights=w)),
           "same_speaker": float(np.average(spk[s] == spk[d], weights=w)),
           "dist_mean": float(np.average(np.abs(dist), weights=w)),
           "agree": float(np.average(agree[both], weights=w[both])) if both.any() else np.nan}
    for k in range(1, 11):
        rec[f"dist_{k}"] = float(w[np.abs(dist) == k].sum() / w.sum())
    rec["dist_gt10"] = float(w[np.abs(dist) > 10].sum() / w.sum())
    # baseline: every pair (j earlier, i target) within `window` turns among the same target turns
    tg = np.unique(d)
    first = df.groupby("dialog").apply(lambda g: g.index.to_numpy()[np.argsort(g.pos.to_numpy())],
                                       include_groups=False)
    bs, bd = [], []
    for i in tg:
        rows = first[dia[i]]
        p = pos[i]
        js = rows[max(0, p - window):p]
        bs += list(js)
        bd += [i] * len(js)
    bs, bd = np.array(bs, int), np.array(bd, int)
    bb = pd.notna(lab[bs]) & pd.notna(lab[bd])
    rec["agree_base"] = float(np.mean(lab[bs][bb] == lab[bd][bb]))
    rec["lift"] = rec["agree"] / rec["agree_base"]
    return rec


def hyper_stats(r: pd.DataFrame, df: pd.DataFrame, rng) -> list[dict]:
    e = r[r.kind == "hyper"].astype({"src": int, "dst": int})
    lab = df.lab.to_numpy()
    out = []
    for kind, g in e.groupby("rel"):
        groups = [grp.dst.to_numpy() for _, grp in g.groupby(["dialog", "src"])]

        def purity(labels):
            v = []
            for m in groups:
                x = labels[m]
                x = x[pd.notna(x)]
                if len(x):
                    v.append(pd.Series(x).value_counts().iloc[0] / len(x))
            return float(np.mean(v))

        real = purity(lab)
        shuf = []
        for _ in range(100):
            sl = lab.copy()
            for _, idx in df.groupby("dialog").indices.items():
                sl[idx] = rng.permutation(sl[idx])
            shuf.append(purity(sl))
        out.append({"approach": "W5", "hyperedge": {"hs": "speaker", "hw": "block"}.get(kind, kind),
                    "n": len(groups), "size_mean": float(np.mean([len(m) for m in groups])),
                    "purity": real, "purity_shuffled": float(np.mean(shuf)),
                    "purity_shuffled_95": float(np.quantile(shuf, 0.95))})
    return out


def neighbour_stats(views: dict, df: pd.DataFrame, ds: str) -> tuple[list[dict], dict | None]:
    lab = df.lab.to_numpy()
    out = []
    train = (df.session != 5) if ds == "iemocap" else (df.split == "train")
    pool_freq = df.lab[train].value_counts(normalize=True)

    def chance(dst):        # a random labelled training utterance shares the target's label
        t = pd.Series(lab[dst]).dropna()
        return float(t.map(pool_freq).fillna(0).mean())
    if "B1" in views:
        e = views["B1"][views["B1"].kind == "nbr"].astype({"src": int, "dst": int})
        ok = pd.notna(lab[e.dst.to_numpy()])
        k = int(e.groupby("dst").size().median())
        out.append({"approach": "B1", "k": k, "same_label": float(np.mean(
            lab[e.src.to_numpy()][ok] == lab[e.dst.to_numpy()][ok])), "chance": chance(e.dst.to_numpy())})
    weights = None
    if "B3" in views:
        r = views["B3"]
        c = r[r.kind == "b3"].astype({"src": int, "dst": int, "kept": bool})
        c["cos_rank"] = c.groupby(["seed", "dst"]).cos.rank(ascending=False, method="first")
        kept = c[c.kept]
        k = int(kept.groupby(["seed", "dst"]).size().median())
        knn = c[c.cos_rank <= k]
        for nm, e in (("B3 kept", kept), (f"B3 candidates, top {k} by cosine", knn)):
            ok = pd.notna(lab[e.dst.to_numpy()])
            out.append({"approach": nm, "k": k, "same_label": float(np.mean(
                lab[e.src.to_numpy()][ok] == lab[e.dst.to_numpy()][ok])), "chance": chance(e.dst.to_numpy())})
        rho = c.groupby(["seed", "dst"]).apply(lambda g: g.weight.rank().corr(g.cos.rank()), include_groups=False)
        out.append({"approach": "B3 learned score vs cosine", "spearman_mean": float(rho.mean()),
                    "kept_cos_rank_mean": float(kept.cos_rank.mean()),
                    "kept_outside_cos_top_k": float(np.mean(kept.cos_rank > k))})
        w = r[r.kind == "b3_weights"]
        if len(w) and "parts" in w and w["parts"].notna().all():
            parts = w.iloc[0]["parts"]
            shares = []
            for wt in w.weight:
                a = np.array(wt)                         # (heads, dims), squared weights
                bounds = np.cumsum([0] + list(parts.values()))
                tot = a.sum()
                shares.append({m: float(a[:, bounds[i]:bounds[i + 1]].sum() / tot) for i, m in enumerate(parts)})
            weights = {m: float(np.mean([s[m] for s in shares])) for m in parts}
    return out, weights


STOP = set("""the a an and or but if then so to of in on at for with from by as is are was were be been am i you he she
it we they me him her us them my your his its our their this that these those what which who whom whose do does did
not no yes yeah okay ok oh just like know mean well right there here have has had will would can could should get
got go going gonna want really very too all any some one about out up down now than when where why how just don't
i'm it's that's you're can't didn't""".split())


def _words(t: str) -> set:
    import re
    return {w for w in re.findall(r"[a-z']+", str(t).lower()) if len(w) >= 3 and w not in STOP}


def pair_features(src: np.ndarray, dst: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """Plain properties of linked pairs (src = the turn listened to, dst = the turn it informs)."""
    spk, lab, txt = df.speaker.to_numpy(), df.lab.to_numpy(), df.text.to_numpy()
    n_w = df.text.str.split().str.len().to_numpy()
    both = pd.notna(lab[src]) & pd.notna(lab[dst])
    words = df.text.map(_words).to_numpy()
    return pd.DataFrame({
        "same speaker": spk[src] == spk[dst],
        "same emotion": np.where(both, lab[src] == lab[dst], np.nan),
        "listened-to turn is a question": np.array(["?" in str(t) for t in txt[src]]),
        "target is short (<= 3 words)": n_w[dst] <= 3,
        "listened-to turn is short (<= 3 words)": n_w[src] <= 3,
        "they share a content word": np.array([len(words[a] & words[b]) > 0 for a, b in zip(src, dst)]),
    })


def profile(views: dict, df: pd.DataFrame, ds: str, window: int, rng) -> pd.DataFrame:
    """Each approach's links against chance pairs of the same targets (erc_results.md, the views plan):
    context links against every earlier turn within `window` (W4: every other turn of the dialogue),
    neighbours against random labelled training utterances."""
    pos, dia = df.pos.to_numpy(), df.dialog.to_numpy()
    order = df.groupby("dialog").apply(lambda g: g.index.to_numpy()[np.argsort(g.pos.to_numpy())],
                                       include_groups=False)
    train = np.flatnonzero(((df.session != 5) if ds == "iemocap" else (df.split == "train")).to_numpy()
                           & df.lab.notna().to_numpy())
    sets = []
    for name in ("W2", "W3", "W3rnd", "W4"):
        if name in views:
            e = context_rows(name, views[name], df)
            if name == "W4":
                e = e.groupby(["src", "dst"], as_index=False).weight.sum()
            cs, cd = [], []
            for i in np.unique(e.dst):
                rows = order[dia[i]]
                js = [j for j in rows if j != i] if name == "W4" else list(rows[max(0, pos[i] - window):pos[i]])
                cs += js
                cd += [i] * len(js)
            sets.append((name, e.src.to_numpy(), e.dst.to_numpy(), e.weight.to_numpy(), np.array(cs), np.array(cd)))
    nbr = []
    if "B1" in views:
        e = views["B1"][views["B1"].kind == "nbr"].astype({"src": int, "dst": int})
        nbr.append(("B1 (kNN neighbours)", e))
    if "B3" in views:
        c = views["B3"][views["B3"].kind == "b3"].astype({"src": int, "dst": int, "kept": bool})
        nbr.append(("B3 (kept by the learned scorer)", c[c.kept & (c.seed == 0)]))
    for name, e in nbr:
        tg = np.unique(e.dst)
        cd = np.repeat(tg, 20)
        sets.append((name, e.src.to_numpy(), e.dst.to_numpy(), np.ones(len(e)), rng.choice(train, len(cd)), cd))
    rows = []
    for name, s_, d_, w, cs, cd in sets:
        f, c = pair_features(s_, d_, df), pair_features(cs.astype(int), cd.astype(int), df)
        for col in f.columns:
            ok, okc = f[col].notna().to_numpy(), c[col].notna().to_numpy()
            linked = float(np.average(f[col][ok].astype(float), weights=w[ok]))
            chance = float(c[col][okc].astype(float).mean())
            rows.append({"approach": name, "property": col, "linked": linked, "chance": chance,
                         "ratio": linked / chance if chance > 0 else np.nan})
    return pd.DataFrame(rows)


def sentences(prof: pd.DataFrame) -> list[str]:
    out = []
    for name, g in prof.groupby("approach", sort=False):
        g = g.assign(strength=np.abs(np.log(g.ratio.clip(lower=1e-6))))
        parts = [f"{r.property}: {r.linked:.0%} vs {r.chance:.0%} by chance (x{r.ratio:.2f})"
                 for r in g.sort_values("strength", ascending=False).itertuples() if r.strength > np.log(1.15)]
        out.append(f"{name}: " + ("; ".join(parts) if parts else "no property differs from chance by 15 % or more"))
    return out


def plots(out: Path, ctx: pd.DataFrame, nb: pd.DataFrame, hy: pd.DataFrame, ds: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for _, r in ctx.iterrows():
        ax[0].plot(range(1, 11), [r[f"dist_{k}"] for k in range(1, 11)], marker="o", ms=3,
                   label=f"{r.approach}{'' if r.approach != 'W4' else ' (learned, weighted)'}")
    ax[0].set(xlabel="distance in turns", ylabel="share of links", title=f"{ds}: how far the links reach")
    ax[0].legend(fontsize=8, frameon=False)
    nbl = nb.dropna(subset=["same_label"]) if "same_label" in nb else nb.iloc[:0]
    names = list(ctx.approach) + [f"W5 {h}" for h in hy.hyperedge] + list(nbl.approach)
    vals = list(ctx.lift) + list(hy.purity / hy.purity_shuffled) + list(nbl.same_label / nbl.chance)
    ax[1].barh(range(len(names)), vals, color="#2F5FA0")
    ax[1].axvline(1, color="#A32D2D", ls="--", lw=1)
    ax[1].set_yticks(range(len(names)), names, fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="same emotion: linked / chance (1 = chance)", title="do links join turns of one emotion?")
    for i, v in enumerate(vals):
        ax[1].text(v, i, f" {v:.2f}", va="center", fontsize=8)
    cnt = ctx[ctx.approach != "W4"]                 # W4 keeps k per node by design (its weights are not counts)
    ax[2].bar(range(len(cnt)), cnt.links_per_turn, color="#D9692A")
    ax[2].set_xticks(range(len(cnt)), cnt.approach)
    ax[2].set(ylabel="earlier turns linked per turn", title="how many links (W4: k per node, fixed)")
    fig.tight_layout()
    fig.savefig(out / f"views_{ds}.png", dpi=150)
    plt.close(fig)


def draw_dialogue(out: Path, dialog: str, views: dict, df: pd.DataFrame) -> None:
    """One dialogue, one panel per approach (stays on the cluster: it shows the dialogue's labels)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Rectangle
    g = df[df.dialog == dialog].sort_values("pos")
    rows = g.index.to_numpy()
    pos = dict(zip(rows, g.pos))
    spk = {s: i for i, s in enumerate(pd.unique(g.speaker))}
    panels = [n for n in ("W2", "W3", "W3rnd", "W4", "W5", "B1", "B3") if n in views]
    marks = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
    title = {"W2": "W2: every earlier turn within the window (a rule)",
             "W3": "W3: the earlier turns the VLM says the turn responds to",
             "W3rnd": "W3rnd: as many links as W3, drawn at random",
             "W4": "W4: learned edges, layer 1, text nodes, weight >= 0.2 (thicker = heavier)",
             "W5": "W5: speaker hyperedges (dots, one row per speaker) and blocks of turns (boxes)",
             "B1": "B1: gold labels of the turn's nearest training utterances from other dialogues (column)",
             "B3": "B3: gold labels of the neighbours the learned scorer kept (column, seed 0)"}
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(max(11, len(g) * 0.2), 1.9 * len(panels) + 0.8),
                             squeeze=False, gridspec_kw={"height_ratios": [1] * len(panels) + [0.35]})
    for ax, name in zip(axes[:-1, 0], panels):
        r = views[name]
        for _, u in g.iterrows():
            ax.scatter(u.pos, 0, s=30, color=EMO_COL.get(u.lab, "#DDDDDD") if pd.notna(u.lab) else "#FFFFFF",
                       edgecolors="#333333", marker=marks[spk[u.speaker] % len(marks)], zorder=3, lw=0.5)
        if name in ("W2", "W3", "W3rnd", "W4"):
            e = context_rows(name, r, df)
            if name == "W4":
                e = e[(e.layer == 0) & (e.weight >= 0.2)]
            e = e[e.dst.isin(rows) & e.src.isin(rows)]
            span = 1
            for _, x in e.iterrows():
                a, b = pos[x.src], pos[x.dst]
                span = max(span, abs(b - a))
                ax.add_patch(Arc(((a + b) / 2, 0), abs(b - a), abs(b - a) * 0.8, theta1=0, theta2=180,
                                 color="#2F5FA0", lw=0.4 + 1.2 * x.weight, alpha=0.7))
            ax.set_ylim(-0.6, span * 0.42 + 0.3)
        elif name == "W5":
            e = r[(r.kind == "hyper") & (r.dialog == dialog)].astype({"src": int, "dst": int})
            for lvl, (kind, grp) in enumerate(e.groupby("rel")):
                for h, m in grp.groupby("src"):
                    ps = sorted(pos[t] for t in m.dst if t in pos)
                    if kind == "hw":
                        ax.add_patch(Rectangle((ps[0] - 0.4, 0.3), ps[-1] - ps[0] + 0.8, 0.5, fill=False,
                                               ec="#D9692A", lw=0.8))
                    else:
                        ax.scatter(ps, [1.1 + 0.4 * h] * len(ps), s=6, color="#6B7385")
            ax.set_ylim(-1, 3)
        else:
            e = r[(r.kind == "nbr") if name == "B1" else ((r.kind == "b3") & (r.kept == True) & (r.seed == 0))]
            e = e[e.dst.isin(rows)].astype({"src": int, "dst": int})
            for t, grp in e.groupby("dst"):
                for k, src in enumerate(grp.src):
                    lb = df.lab.iloc[src] if src < len(df) else np.nan
                    ax.scatter(pos[t], -0.3 - 0.25 * k, s=8, marker="s",
                               color=EMO_COL.get(lb, "#DDDDDD") if pd.notna(lb) else "#FFFFFF")
            ax.set_ylim(-0.6 - 0.25 * 20, 1)
        ax.set_xlim(-1, g.pos.max() + 1)
        ax.set_yticks([])
        ax.set_title(title[name], loc="left", fontsize=9)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
    leg = axes[-1, 0]
    leg.axis("off")
    from matplotlib.lines import Line2D
    labs = [l for l in EMO_COL if l in set(df.lab.dropna())]
    hs = [Line2D([], [], marker="o", ls="", color=EMO_COL[l], mec="#333333", label=l) for l in labs]
    hs += [Line2D([], [], marker="o", ls="", color="#FFFFFF", mec="#333333", label="no label")]
    hs += [Line2D([], [], marker=marks[i % len(marks)], ls="", color="#FFFFFF", mec="#333333",
                  label=f"speaker {chr(65 + i)}") for i in range(len(spk))]
    leg.legend(handles=hs, loc="center", ncol=min(len(hs), 8), frameon=False, fontsize=8,
               title=f"{dialog}: turns in order; colour = gold emotion, shape = speaker", title_fontsize=8)
    fig.tight_layout()
    (out / "dialogues").mkdir(exist_ok=True)
    fig.savefig(out / "dialogues" / f"{dialog}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(UTTS))
    ap.add_argument("--views", required=True, help="folder of erc_train.py --views records")
    ap.add_argument("--out", default=None, help="default: the views folder")
    ap.add_argument("--window", type=int, default=10, help="chance baseline: pairs within this many earlier turns")
    ap.add_argument("--dialogues", nargs="*", default=None, help="draw these (default: the first 3 test dialogues)")
    a = ap.parse_args()
    views = load(Path(a.views))
    out = Path(a.out or a.views)
    out.mkdir(parents=True, exist_ok=True)
    df = table(a.dataset)
    rng = np.random.default_rng(0)
    ctx = pd.DataFrame([context_stats(n, context_rows(n, views[n], df), df, a.window)
                        for n in ("W2", "W3", "W3rnd", "W4") if n in views])
    hy = pd.DataFrame(hyper_stats(views["W5"], df, rng)) if "W5" in views else pd.DataFrame(
        columns=["hyperedge", "purity", "purity_shuffled"])
    nb_rows, weights = neighbour_stats(views, df, a.dataset)
    nb = pd.DataFrame(nb_rows)
    prof = profile(views, df, a.dataset, a.window, rng)
    for nm, t in (("context", ctx), ("hyper", hy), ("neighbours", nb), ("profile", prof)):
        t.to_csv(out / f"views_{a.dataset}_{nm}.csv", index=False, float_format="%.4f", lineterminator="\n")
    pd.set_option("display.width", 200)
    print(ctx.drop(columns=[c for c in ctx.columns if c.startswith("dist_")]).round(3).to_string(index=False))
    print(hy.round(3).to_string(index=False))
    print(nb.round(3).to_string(index=False))
    lines = sentences(prof)
    lines += [f"W5 {r.hyperedge} hyperedges (a rule: " +
              ("all turns of one speaker" if r.hyperedge == "speaker" else "consecutive turns") +
              f"): {r.n} of mean size {r.size_mean:.1f}; label purity {r.purity:.0%} vs {r.purity_shuffled:.0%} shuffled"
              for r in hy.itertuples()]
    (out / f"views_{a.dataset}_profile.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if weights:
        print("B3 scorer weight share per part:", {k: round(v, 3) for k, v in weights.items()})
        (out / f"views_{a.dataset}_b3_weights.json").write_text(json.dumps(weights) + "\n", encoding="utf-8")
    if len(ctx):
        plots(out, ctx, nb, hy, a.dataset)
    test = df[df.session == 5] if a.dataset == "iemocap" else df[df.split == "test"]
    for dg in a.dialogues or list(pd.unique(test.sort_values(["dialog", "turn"]).dialog))[:3]:
        draw_dialogue(out, dg, views, df)
    print(f"-> {out} (aggregates), {out / 'dialogues'} (stays on the cluster)")


if __name__ == "__main__":
    main()
