"""EXIST: what the models rely on, from the deletion tests (choices.md, "C5 on
EXIST, explanation and cost").

train.py --explain writes, next to each run's oof_outer.csv, one
oof_outer_ablate_<part>.csv per part removed at inference (a node type, a VLM
field, TARGET and MESSAGE together, a relation, all content edges, C5's moment
sequence). Here, per approach and task: the seed ensemble of the full
predictions and of each removal, their ICM-Soft-Norm, AUC and cross-entropy,
and full − removed with the author bootstrap (a positive change = the model
loses that much without the part).

Output: <out>/explain.csv and <out>/ensemble/ (the ensembled predictions).

Usage:
    python src/exist_explain.py --config config.perun.yaml --runs runs/graphs_v3_explain runs/graphs_v3 \\
        --out results/graphs_v3_explain
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
from common import TASKS, load_config, require, setup_stdout
from graph_report import THRESHOLD

KEYS = ["icm_soft_norm", "auc", "ce"]


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--runs", nargs="+", default=["runs/graphs_v3_explain", "runs/graphs_v3"],
                    help="run folders; only runs with ablation files are read")
    ap.add_argument("--out", default="results/graphs_v3_explain")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out)
    (out / "ensemble").mkdir(parents=True, exist_ok=True)
    groups = {}
    dirs_all = [d for r in a.runs for d in sorted(Path(r).glob("*/*_seed*"))]
    for d in dirs_all:
        man = d / "manifest.json"
        if not man.is_file() or d.name.endswith("_smoke") or not list(d.glob("oof_outer_ablate_*.csv")):
            continue
        m = json.load(open(man))
        if len(m["folds"]) != 5:
            continue
        groups.setdefault((m["approach"], m["task"]), []).append(d)
    require(len(groups) > 0, f"finished --explain runs in {a.runs}")
    rows = []
    for (appr, task), dirs in sorted(groups.items()):
        gold = ev.load_gold_frame(cfg, task)
        sub = ev.subsets(gold)["all"]
        cols = [f"p_{c}" for c in TASKS[task]["classes"]]
        parts = sorted({f.name[len("oof_outer_ablate_"):-4] for d in dirs for f in d.glob("oof_outer_ablate_*.csv")})
        require(len(parts) > 0, f"{appr} {task}: ablation files (run with --explain)")

        def ens(name: str):
            fname = "oof_outer.csv" if name == "full" else f"oof_outer_ablate_{name}.csv"
            fs = [d / fname for d in dirs]
            require(all(f.is_file() for f in fs), f"{appr} {task}: {fname} in every seed")
            P = np.mean([ev.load_pred(f, gold, THRESHOLD[task])[0] for f in fs], 0)
            path = out / "ensemble" / f"{appr}_{task}_{name}_oof.csv"
            pd.DataFrame(P, columns=cols).assign(id_EXIST=gold.ids)[["id_EXIST", *cols]].to_csv(path, index=False)
            return ev.load_pred(path, gold, THRESHOLD[task])

        full = ens("full")
        sf = ev.Evaluator(gold, *full, sub).scores()
        rows.append({"approach": appr, "task": task, "removed": "nothing", "seeds": len(dirs),
                     **{k: round(sf[k], 4) for k in KEYS}})
        for part in parts:
            pr = ens(part)
            sp = ev.Evaluator(gold, *pr, sub).scores()
            res = ev.bootstrap_diff(gold, *pr, *full, a.n_boot, 0, "all")      # full − removed
            row = {"approach": appr, "task": task, "removed": part, "seeds": len(dirs),
                   **{k: round(sp[k], 4) for k in KEYS}}
            for k in KEYS:
                lo, hi = res[k]["ci95"]
                row[f"loss_{k}"] = round(res[k]["diff"], 4)
                row[f"ci_{k}"] = f"[{lo:+.4f}, {hi:+.4f}]" + (" *" if lo > 0 or hi < 0 else "")
            rows.append(row)
        print(f"  done: {appr} {task} ({len(dirs)} seeds, {len(parts)} removals)", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "explain.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print("\nfull − removed (positive = the model needs the part; ce: negative = worse without it)")
    print(t.to_string(index=False))
    print(f"\nwrote {out}/explain.csv")


if __name__ == "__main__":
    main()
