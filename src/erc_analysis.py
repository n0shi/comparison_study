"""ERC extension: where does context help? Subsets of one frozen run set.

Descriptive analysis of finished runs (no training, nothing chosen on it), on
the seed ensembles of erc_report.py:

  shift_self  the label differs from the same speaker's previous utterance
              (yes / no / first = the speaker's first utterance)
  shift_any   the label differs from the previous utterance of the dialogue
  kind        IEMOCAP only: improvised or scripted dialogue
  position    the first 3 turns of the dialogue (little context) or later

For each subset: utterances, every approach's weighted F1 and accuracy, and
the paired bootstrap (over dialogues, within the subset) of chosen pairs.
C1 - C1_rep is the noise floor of each subset. Previous utterances are the
previous ones in the run (labelled in the setup's classes): with our
features, unlabelled turns (xxx, oth) are skipped.

Usage:
    python src/erc_analysis.py --runs runs/erc/iemocap_lit_iemocap_test --features lit --dataset iemocap
    python src/erc_analysis.py --runs runs/erc/meld_lit_meld_test --features lit --dataset meld
    python src/erc_analysis.py --runs runs/erc/iemocap_ours_six --features ours
    python src/erc_analysis.py --runs runs/erc/iemocap_lit_iemocap --extra W2_w1 W2_w2 --pairs W2_w1:W2 W2_w2:W2
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout
from erc_report import ORDER, ensemble, scores

PAIRS = ["W2:C5", "W2:C2", "W2:C1_rep", "C5:C1_rep", "C3:W2", "W2nospk:W2", "C1:C1_rep"]
FIRST_TURNS = 3


def order_table(a) -> pd.DataFrame:
    """utt_id, dialog, turn, speaker for every utterance of the dataset."""
    if a.features == "lit":
        import erc_lit_data
        df, _, _ = erc_lit_data.load(a.dataset, a.lit_dir)
    else:
        df = pd.read_csv(a.utts, keep_default_na=False)
    return df[["utt_id", "dialog", "turn", "speaker"]]


def add_subsets(t: pd.DataFrame) -> pd.DataFrame:
    t = t.sort_values(["dialog", "turn"]).reset_index(drop=True)
    prev_any = t.groupby("dialog").y.shift(1)
    prev_self = t.groupby(["dialog", "speaker"]).y.shift(1)
    t["shift_any"] = np.where(prev_any.isna(), "first", np.where(prev_any != t.y, "yes", "no"))
    t["shift_self"] = np.where(prev_self.isna(), "first", np.where(prev_self != t.y, "yes", "no"))
    t["position"] = np.where(t.groupby("dialog").cumcount() < FIRST_TURNS, f"first{FIRST_TURNS}", "later")
    kind = t.dialog.str.extract(r"_(impro|script)", expand=False)
    if kind.notna().all():
        t["kind"] = kind
    return t


def boot_diff(pa, pb, y, dialog, n_boot, rng):
    """point and 95 % interval of scores(pa) - scores(pb) for wF1 and acc, resampling dialogues."""
    groups = pd.Series(np.arange(len(y))).groupby(dialog).indices
    keys = list(groups)
    point = scores(pa, y, None)[:2] - scores(pb, y, None)[:2]
    bs = []
    for _ in range(n_boot):
        ix = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        bs.append(scores(pa[ix], y[ix], None)[:2] - scores(pb[ix], y[ix], None)[:2])
    bs = np.array(bs)
    return point, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def main() -> None:
    setup_stdout()
    warnings.filterwarnings("ignore", category=UserWarning)   # sklearn: a class absent from a subset
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--features", default="lit", choices=["lit", "ours"])
    ap.add_argument("--dataset", default="iemocap", choices=["iemocap", "meld"])
    ap.add_argument("--lit_dir", default="/mnt/project/perun2601420/erc_data/lit_features/m3net")
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances.csv")
    ap.add_argument("--pairs", nargs="+", default=PAIRS, help="A:B = A minus B")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--extra", nargs="*", default=[], help="variant folders to add, e.g. W2_w1 W2_soft")
    a = ap.parse_args()

    runs = Path(a.runs)
    names = [n for n in ORDER if (runs / n).is_dir()] + [n for n in a.extra if (runs / n).is_dir()]
    ens = {n: ensemble(runs / n) for n in names}
    ref, cls = ens[names[0]]
    pc = [f"p_{c}" for c in cls]
    order = order_table(a)
    require(ref.utt_id.isin(order.utt_id).all(), "every evaluated utterance is in the order table",
            found=int((~ref.utt_id.isin(order.utt_id)).sum()))
    t = add_subsets(ref[["utt_id", "y"]].merge(order, on="utt_id", how="left"))
    probs = {}
    for n, (e, _) in ens.items():
        require(set(e.utt_id) == set(t.utt_id), f"{n} has the rows of {names[0]}")
        probs[n] = e.set_index("utt_id").loc[t.utt_id, pc].to_numpy()
    y = t.y.to_numpy()
    pairs = [p.split(":") for p in a.pairs if all(x in ens for x in p.split(":"))]

    subsets = [("all", np.ones(len(t), bool))]
    for col in ["shift_self", "shift_any", "position", "kind"]:
        if col in t:
            subsets += [(f"{col}={v}", (t[col] == v).to_numpy()) for v in sorted(t[col].unique())]

    print(f"{runs}: {len(t)} utterances in {t.dialog.nunique()} dialogues, classes {cls}")
    rng = np.random.default_rng(0)
    for name, m in subsets:
        print(f"\n== {name}: {int(m.sum())} utterances ({m.mean():.1%}) in {t.dialog[m].nunique()} dialogues")
        tab = pd.DataFrame([[n, *scores(probs[n][m], y[m], None)[:2]] for n in names],
                           columns=["approach", "wF1", "acc"]).set_index("approach").T
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
        rows = []
        for pa, pb in pairs:
            point, lo, hi = boot_diff(probs[pa][m], probs[pb][m], y[m], t.dialog[m].to_numpy(), a.n_boot, rng)
            rows.append([f"{pa} - {pb}"] + [f"{point[k]:+.4f}{' *' if (lo[k] > 0 or hi[k] < 0) else ''} "
                                            f"[{lo[k]:+.3f}, {hi[k]:+.3f}]" for k in range(2)])
        print(pd.DataFrame(rows, columns=["pair", "wF1", "acc"]).to_string(index=False))
    print("\n* = 95 % interval (dialogue bootstrap) excludes 0; C1 - C1_rep is the noise floor of the subset.")


if __name__ == "__main__":
    main()
