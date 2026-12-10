"""EXIST: exact Shapley values of node groups per video (choices.md, "Shapley
values over node groups").

train.py --shapley writes, next to each run's oof_outer.csv,
oof_outer_shapley.csv.gz: the outer fold predicted once per coalition of the 7
players (TARGET, MESSAGE, SITUATION, PEOPLE, speech, clip, org; bit j of
`coalition` set = player j stays). Here, per approach and task: the seed
ensemble of each coalition's predicted probabilities, then per video and class

    phi_i = sum over S without i of |S|! (n-|S|-1)! / n! * (v(S + i) - v(S))

with v(empty) the base (hub only) and v(all) the full model, so that
base + sum_i phi_i = full. Also the leave-one-out effect v(all) - v(all - i)
(what --explain measures) and the Shapley interaction of TARGET and MESSAGE.

Output (<out>):
    phi_<approach>_<task>.csv   one row per video and class: base, full, phi_<player>,
                                loo_<player>, the annotators' share of the class (gold)
    summary.csv                 per player: mean phi, mean |phi| with a video bootstrap
                                (95 %), mean |loo|; the TARGET x MESSAGE interaction

Usage:
    python src/exist_shapley.py --config config.perun.yaml --runs runs/graphs_v3_shapley \\
        --out results/graphs_v3_shapley
"""
from __future__ import annotations

import argparse
import json
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
from common import TASKS, load_config, require, setup_stdout

PLAYERS = ["TARGET", "MESSAGE", "SITUATION", "PEOPLE", "speech", "clip", "org"]   # train.SHAPLEY_PLAYERS
N = len(PLAYERS)
FULL = 2 ** N - 1
POP = np.array([bin(m).count("1") for m in range(2 ** N)])


def shapley(V: np.ndarray) -> np.ndarray:
    """V: (videos, 2^N) coalition values -> (videos, N) exact Shapley values."""
    w = np.array([factorial(s) * factorial(N - s - 1) / factorial(N) for s in range(N)])
    phi = np.zeros((V.shape[0], N))
    for i in range(N):
        S = np.array([m for m in range(2 ** N) if not m >> i & 1])
        phi[:, i] = ((V[:, S | 1 << i] - V[:, S]) * w[POP[S]]).sum(1)
    return phi


def interaction(V: np.ndarray, i: int, j: int) -> np.ndarray:
    """Shapley interaction index of players i and j, per video."""
    w = np.array([factorial(s) * factorial(N - s - 2) / factorial(N - 1) for s in range(N - 1)])
    S = np.array([m for m in range(2 ** N) if not (m >> i & 1 or m >> j & 1)])
    bi, bj = 1 << i, 1 << j
    return ((V[:, S | bi | bj] - V[:, S | bi] - V[:, S | bj] + V[:, S]) * w[POP[S]]).sum(1)


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--runs", nargs="+", default=["runs/graphs_v3_shapley"])
    ap.add_argument("--out", default="results/graphs_v3_shapley")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for d in (d for r in a.runs for d in sorted(Path(r).glob("*/*_seed*"))):
        man, f = d / "manifest.json", d / "oof_outer_shapley.csv.gz"
        if d.name.endswith("_smoke") or not (man.is_file() and f.is_file()):
            continue
        m = json.load(open(man))
        if len(m["folds"]) == 5:
            groups.setdefault((m["approach"], m["task"]), []).append(f)
    require(len(groups) > 0, f"finished --shapley runs in {a.runs}")
    rng = np.random.default_rng(0)
    rows = []
    for (appr, task), files in sorted(groups.items()):
        gold = ev.load_gold_frame(cfg, task)
        classes = TASKS[task]["classes"]
        df = pd.concat([pd.read_csv(f, dtype={"id_EXIST": str}) for f in files])
        df = df.groupby(["id_EXIST", "coalition"])[[f"p_{c}" for c in classes]].mean().reset_index()
        n_coal = df.groupby("id_EXIST").coalition.nunique()
        require((n_coal == 2 ** N).all(), f"{appr} {task}: every video has all {2 ** N} coalitions",
                expected=2 ** N, found=int(n_coal.min()))
        ids = [i for i in gold.ids if i in set(df.id_EXIST)]
        require(len(ids) == len(gold.ids), f"{appr} {task}: every gold video predicted",
                expected=len(gold.ids), found=len(ids))
        gidx = {i: k for k, i in enumerate(gold.ids)}
        frames = []
        for ci, c in enumerate(classes):
            if task == "3_1" and c == "NO":
                continue                                  # binary: YES carries it all
            V = df.pivot(index="id_EXIST", columns="coalition", values=f"p_{c}").loc[ids].to_numpy()
            phi = shapley(V)
            err = np.abs(V[:, 0] + phi.sum(1) - V[:, FULL]).max()
            require(err < 1e-6, "base + sum of phi = full prediction", expected="< 1e-6", found=err)
            loo = np.stack([V[:, FULL] - V[:, FULL ^ 1 << i] for i in range(N)], 1)
            tm = interaction(V, 0, 1)
            fr = pd.DataFrame({"id_EXIST": ids, "class": c, "base": V[:, 0], "full": V[:, FULL],
                               **{f"phi_{p}": phi[:, i] for i, p in enumerate(PLAYERS)},
                               **{f"loo_{p}": loo[:, i] for i, p in enumerate(PLAYERS)},
                               "inter_TARGET_MESSAGE": tm,
                               "gold": gold.soft[[gidx[i] for i in ids], ci],
                               "speech": np.asarray(gold.speech)[[gidx[i] for i in ids]]})
            frames.append(fr)
            boot = rng.integers(0, len(ids), (a.n_boot, len(ids)))
            for i, p in enumerate(PLAYERS):
                ab = np.abs(phi[:, i])
                bs = ab[boot].mean(1)
                rows.append({"approach": appr, "task": task, "class": c, "player": p, "seeds": len(files),
                             "mean_phi": phi[:, i].mean(), "mean_abs_phi": ab.mean(),
                             "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                             "mean_abs_loo": np.abs(loo[:, i]).mean(),
                             "base": V[:, 0].mean(), "full": V[:, FULL].mean()})
            rows.append({"approach": appr, "task": task, "class": c, "player": "TARGET x MESSAGE",
                         "seeds": len(files), "mean_phi": tm.mean(), "mean_abs_phi": np.abs(tm).mean()})
            print(f"{appr} {task} {c}: base {V[:, 0].mean():.3f} full {V[:, FULL].mean():.3f}  "
                  + "  ".join(f"{p} {np.abs(phi[:, i]).mean():.3f}" for i, p in enumerate(PLAYERS))
                  + f"  TxM {tm.mean():+.3f}", flush=True)
        pd.concat(frames).round(5).to_csv(out / f"phi_{appr}_{task}.csv", index=False)
    pd.DataFrame(rows).round(5).to_csv(out / "summary.csv", index=False)
    print(f"wrote {out}/summary.csv")


if __name__ == "__main__":
    main()
