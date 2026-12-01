"""ERC, our IEMOCAP track: choose each approach's trial on dev (cluster/erc_tune.slurm).

For every approach (C1 C2 C3 C5 W2) and trial t0-t9 in
runs/erc/iemocap_ours_robertaft_wavlm17_six/<A>_t<k>: the weighted F1 of the
3-seed ensemble on the leave-one-session-out predictions of sessions 1-4. The
trial with the highest score is chosen (ties: the lower trial number). Writes
outputs/erc/tune_chosen.txt ("<approach> <trial>" per line) and prints the
table. Reads nothing of session 5.

Usage:
    python src/erc_tune_select.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import require, setup_stdout
from erc_report import ensemble, scores

APPROACHES = ["C1", "C2", "C3", "C5", "W2"]


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/erc/iemocap_ours_robertaft_wavlm17_six")
    ap.add_argument("--out", default="outputs/erc/tune_chosen.txt")
    a = ap.parse_args()
    rows = []
    for A in APPROACHES:
        for k in range(10):
            f = Path(a.runs) / f"{A}_t{k}"
            require(f.is_dir(), f"{f} exists")
            e, cls = ensemble(f)
            require(e.attrs["n_seeds"] == 3, f"{f}: 3 seeds", found=e.attrs["n_seeds"])
            rows.append(dict(approach=A, trial=k, wF1=scores(e[[f"p_{c}" for c in cls]].to_numpy(), e.y.to_numpy(), None)[0]))
    t = pd.DataFrame(rows)
    print(t.pivot(index="trial", columns="approach", values="wF1").to_string(float_format=lambda v: f"{v:.4f}"))
    best = t.sort_values(["approach", "wF1", "trial"], ascending=[True, False, True]).groupby("approach").head(1)
    print("\nchosen:\n" + best.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    Path(a.out).write_text("".join(f"{r.approach} {r.trial}\n" for r in best.itertuples()), encoding="utf-8")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
