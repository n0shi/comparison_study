"""ERC extension: read a set of runs (erc_train.py) as EXIST's results are read.

For one run folder (e.g. runs/erc/iemocap_lit_iemocap): every approach's seed
ensemble (mean of the seeds' probabilities), its metrics, and the paired
bootstrap of each approach minus C1, resampling dialogues (the unit that
shares context and speakers; 1000 draws, 95 % interval). The noise floor is
C1 against C1 trained with other seeds (folder C1_rep, erc_train.py --seeds
5 6 7 8 9 --tag _rep): a difference counts only if its interval excludes 0
and it is larger than that floor (choices.md, the reading rule).

Combinations (--combos, e.g. C5+W2): the mean of two approaches' seed
ensembles, added as a row of its own. A combination's gain over its parts can
come from averaging alone, so C5+W2 is read against C5+C2 (random edges) and
C5+C0 (no context), never against C5 alone.

Metrics: weighted F1 (the literature's), accuracy, macro F1, and cross-entropy
against the evaluators' soft labels when the run has them (IEMOCAP).

Usage:
    python src/erc_report.py --runs runs/erc/iemocap_lit_iemocap
"""
from __future__ import annotations

import json
from pathlib import Path

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import require, setup_stdout

ORDER = ["C0", "C5", "C1", "C1_rep", "C2", "C3", "W2", "W2nospk"]
COMBOS = ["C5+W2", "C5+W2nospk", "C5+C3", "C5+C2", "C5+C0"]
METRICS = ["wF1", "acc", "mF1", "CE_soft"]


def ensemble(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    seeds = sorted(folder.glob("seed*.csv"))
    require(len(seeds) > 0, f"{folder} has seed*.csv")
    dfs = [pd.read_csv(s) for s in seeds]
    pcols = [c for c in dfs[0].columns if c.startswith("p_")]
    base = dfs[0][["utt_id", "y"]].copy()
    for d in dfs[1:]:
        require((d.utt_id.to_numpy() == base.utt_id.to_numpy()).all(), f"{folder}: seeds share the rows")
    base[pcols] = np.mean([d[pcols].to_numpy() for d in dfs], 0)
    base["dialog"] = base.utt_id.str.rsplit("_", n=1).str[0]
    base.attrs["n_seeds"] = len(seeds)
    return base, [c[2:] for c in pcols]


def scores(p: np.ndarray, y: np.ndarray, q: np.ndarray | None) -> np.ndarray:
    pred = p.argmax(1)
    ce = np.nan
    if q is not None:
        ok = q.sum(1) > 0
        if ok.any():
            qq = q[ok] / q[ok].sum(1, keepdims=True)
            ce = -(qq * np.log(np.clip(p[ok], 1e-7, 1))).sum(1).mean()
    return np.array([f1_score(y, pred, average="weighted"), accuracy_score(y, pred),
                     f1_score(y, pred, average="macro"), ce])


def main() -> None:
    setup_stdout()
    warnings.filterwarnings("ignore", "All-NaN slice")   # CE without soft labels
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ref", default="C1")
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv", help="soft labels (IEMOCAP)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--combos", nargs="*", default=COMBOS, help="A+B = mean of the two seed ensembles")
    a = ap.parse_args()

    runs = Path(a.runs)
    names = [n for n in ORDER if (runs / n).is_dir()] + sorted(
        p.name for p in runs.iterdir() if p.is_dir() and p.name not in ORDER)
    ens = {n: ensemble(runs / n) for n in names}
    for c in a.combos:
        parts = c.split("+")
        if all(p in ens for p in parts):
            e = ens[parts[0]][0].copy()
            pcols = [k for k in e.columns if k.startswith("p_")]
            for p in parts[1:]:
                require((ens[p][0].utt_id.to_numpy() == e.utt_id.to_numpy()).all(), f"{c}: parts share the rows")
            e[pcols] = np.mean([ens[p][0][pcols].to_numpy() for p in parts], 0)
            e.attrs["n_seeds"] = sum(ens[p][0].attrs["n_seeds"] for p in parts)
            ens[c] = (e, ens[parts[0]][1])
    require(a.ref in ens, f"reference {a.ref} in {runs}", found=names)
    ref, cls = ens[a.ref]
    soft = None
    if Path(a.utts).is_file():
        u = pd.read_csv(a.utts, keep_default_na=False).set_index("utt_id")
        if ref.utt_id.isin(u.index).all():
            soft = np.array([[json.loads(s).get(c, 0.0) for c in cls] for s in u.loc[ref.utt_id, "soft"]])
    y = ref.y.to_numpy()
    pc = [f"p_{c}" for c in cls]

    print(f"{runs}: {len(ref)} utterances in {ref.dialog.nunique()} dialogues; soft labels "
          f"{'yes' if soft is not None else 'no'}")
    tab = []
    for n, (e, _) in ens.items():
        require((e.utt_id.to_numpy() == ref.utt_id.to_numpy()).all(), f"{n} has the rows of {a.ref}")
        tab.append([n, e.attrs["n_seeds"], *scores(e[pc].to_numpy(), y, soft)])
    print("\nseed ensembles")
    print(pd.DataFrame(tab, columns=["approach", "seeds", *METRICS]).to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    # paired bootstrap over dialogues, every approach minus the reference
    rng = np.random.default_rng(0)
    groups = ref.groupby("dialog").indices
    keys = list(groups)
    draws = [np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
             for _ in range(a.n_boot)]
    p_ref = ref[pc].to_numpy()
    rows = []
    for n, (e, _) in ens.items():
        if n == a.ref:
            continue
        p = e[pc].to_numpy()
        point = scores(p, y, soft) - scores(p_ref, y, soft)
        bs = np.array([scores(p[ix], y[ix], None if soft is None else soft[ix]) -
                       scores(p_ref[ix], y[ix], None if soft is None else soft[ix]) for ix in draws])
        lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
        rows.append([n] + [f"{point[k]:+.4f}{' *' if (lo[k] > 0 or hi[k] < 0) else ''} "
                           f"[{lo[k]:+.3f}, {hi[k]:+.3f}]" if np.isfinite(point[k]) else "-"
                           for k in range(len(METRICS))])
    print(f"\nminus {a.ref} (paired bootstrap over dialogues, {a.n_boot} draws; * = 95 % interval excludes 0; "
          f"CE: lower is better)")
    print(pd.DataFrame(rows, columns=["approach", *METRICS]).to_string(index=False))
    if "C1_rep" in ens:
        print("\nnoise floor = the C1_rep row: same network and settings, other seeds. A difference counts only if "
              "it is starred and larger than this floor in the same metric.")


if __name__ == "__main__":
    main()
