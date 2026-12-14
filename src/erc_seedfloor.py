"""ERC: ten-seed ensembles and per-approach seed floors (erc_results.md, finding 41).

For each approach name X in --runs: its seeds are the seed*.csv files of folder X
and, if present, of X_rep (seeds 5-9 run separately). The ensemble of all seeds
is scored, and the approach's seed floor is |wF1(ensemble of seeds 0-4) −
wF1(ensemble of seeds 5-9)|. For each pair A:B the dialogue bootstrap of A − B
(all seeds) is printed; the difference counts when its interval excludes 0
AND it is larger than the larger floor of A and B.

With fewer than 10 seeds (seeds 0-4 only) an approach has no floor of its own;
--floor NAME=VALUE gives it one (the floor its 10-seed run measured).

Usage:
    python src/erc_seedfloor.py --runs runs/erc/iemocap_ours_robertaft_wavlm17_six_test \\
        --approaches W2_tuned C5_tuned --pairs W2_tuned:C5_tuned
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout
from erc_analysis import boot_diff
from erc_report import scores


def seeds(runs: Path, name: str) -> dict:
    out = {}
    for f in [runs / name, runs / f"{name}_rep"]:
        if f.is_dir():
            for c in sorted(f.glob("seed*.csv")):
                m = re.fullmatch(r"seed(\d+)\.csv", c.name)
                if not m:                      # e.g. seed0_dev.csv (C0x on MELD predicts dev alongside)
                    continue
                s = int(m.group(1))
                require(s not in out, f"{name}: seed {s} only once")
                out[s] = pd.read_csv(c)
    require(len(out) > 0, f"{runs / name} has seeds")
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--approaches", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B = A minus B")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--floor", nargs="*", default=[], metavar="NAME=VALUE",
                    help="the floor of an approach run with fewer than 10 seeds (its 10-seed run's floor)")
    ap.add_argument("--pair_seeds", type=int, default=0,
                    help="pairs use only seeds 0..N-1 of both sides (a 5-seed approach against 10-seed ones)")
    a = ap.parse_args()
    runs = Path(a.runs)
    probs, floors, ref = {}, {}, None
    print(f"{runs}")
    print(f"{'approach':16s} seeds   wF1   seeds0-4 seeds5-9  floor")
    for n in a.approaches:
        sd = seeds(runs, n)
        base = sd[min(sd)]
        pc = [c for c in base.columns if c.startswith("p_")]
        for d in sd.values():
            require((d.utt_id.to_numpy() == base.utt_id.to_numpy()).all(), f"{n}: seeds share the rows")
        if ref is None:
            ref = base
        require((base.utt_id.to_numpy() == ref.utt_id.to_numpy()).all(), f"{n} has the rows of {a.approaches[0]}")
        y = base.y.to_numpy()
        allp = np.mean([d[pc].to_numpy() for d in sd.values()], 0)
        lo = [s for s in sd if s <= 4]
        hi = [s for s in sd if s >= 5]
        f_lo = scores(np.mean([sd[s][pc].to_numpy() for s in lo], 0), y, None)[0] if lo else np.nan
        f_hi = scores(np.mean([sd[s][pc].to_numpy() for s in hi], 0), y, None)[0] if hi else np.nan
        given = dict(f.rsplit("=", 1) for f in a.floor)
        pairp = np.mean([d[pc].to_numpy() for s, d in sd.items() if s < a.pair_seeds], 0) if a.pair_seeds else allp
        probs[n], floors[n] = pairp, abs(f_lo - f_hi) if lo and hi else float(given.get(n, "nan"))
        print(f"{n:16s} {len(sd):5d} {scores(allp, y, None)[0]:.4f}  {f_lo:.4f}   {f_hi:.4f}  {floors[n]:.4f}")
    y = ref.y.to_numpy()
    dialog = ref.utt_id.str.rsplit("_", n=1).str[0].to_numpy()
    rng = np.random.default_rng(0)
    if a.pairs:
        print(f"\npair ({f'seeds 0-{a.pair_seeds - 1}' if a.pair_seeds else 'all seeds'}; * = interval excludes 0; "
              "COUNTS = also above both seed floors)")
    for p in a.pairs:
        x, z = p.split(":")
        pt, lo, hi = boot_diff(probs[x], probs[z], y, dialog, a.n_boot, rng)
        sig = lo[0] > 0 or hi[0] < 0
        fl = np.nanmax([floors[x], floors[z]])
        verdict = "COUNTS" if sig and abs(pt[0]) > fl else ("* but within the seed floor" if sig else "")
        print(f"  {x} - {z}: {pt[0]:+.4f} [{lo[0]:+.3f}, {hi[0]:+.3f}] floor {fl:.4f}  {verdict}")


if __name__ == "__main__":
    main()
