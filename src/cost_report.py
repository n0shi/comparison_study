"""What every approach costs, on all three datasets (choices.md, "C5 on EXIST,
explanation and cost"; PLAN goal 4).

  --logs   every Slurm job of the study from its log files (logs/<name>_<job>[_<task>].out):
           elapsed time per task = last write of the .out / .err - the .out's
           creation (the file system keeps creation times; sacct is not
           available on Perun), whether the .err holds a Traceback, the first
           line of the .out (what the task ran). -> <out>/jobs.csv and the
           sum per job name -> <out>/job_names.csv (all tasks, failed and
           repeated ones included: what was spent, an upper bound on one pass)
  --exist  per graph approach and task (outputs/costs.jsonl, written by
           train.py): GPU-hours of the tuning (20 trials x 3 seeds x 5 folds) and
           of one training run (5 folds), parameters (manifests), ICM-Soft-Norm
           of the seed ensemble and its change against C1 (results/<v>/summary.csv)
           -> <out>/exist_cost.csv
  --erc    per ERC approach and dataset (summary.json of the 10-seed / 5-seed test
           runs: training seconds per run, parameters, peak GPU memory,
           inference ms per dialogue; C0x: minutes per run) and the weighted F1
           of the seed ensemble, its change against C1 -> <out>/erc_cost.csv

Usage (package root, Perun):
    python src/cost_report.py --logs --exist --erc
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import setup_stdout

LOG_RE = re.compile(r"^(?P<name>.+?)_(?P<job>\d{5,})(?:_(?P<task>\d+))?\.out$")


def birth(p: Path) -> float | None:
    st = os.stat(p)
    b = getattr(st, "st_birthtime", None)
    if b:
        return float(b)
    try:                                   # Linux: statx through the stat command
        import subprocess
        w = int(subprocess.run(["stat", "-c", "%W", str(p)], capture_output=True, text=True).stdout.strip() or 0)
        return float(w) if w > 0 else None
    except Exception:
        return None


def logs(a, out: Path) -> None:
    rows = []
    for f in sorted(Path(a.logs_dir).glob("*.out")):
        m = LOG_RE.match(f.name)
        if not m:
            continue
        err = f.with_suffix(".err")
        b = birth(f)
        end = max(f.stat().st_mtime, err.stat().st_mtime if err.is_file() else 0)
        first = ""
        try:
            with open(f, encoding="utf-8", errors="replace") as h:
                for line in h:
                    if line.strip() and not line.startswith(("name,", "NVIDIA", "bash:")):
                        first = line.strip()[:120]
                        break
        except OSError:
            pass
        failed = err.is_file() and "Traceback" in err.read_text(encoding="utf-8", errors="replace")
        rows.append(dict(name=m["name"], job=int(m["job"]), task=int(m["task"]) if m["task"] else -1,
                         hours=round((end - b) / 3600, 4) if b else np.nan, failed=failed, first=first))
    t = pd.DataFrame(rows)
    t.to_csv(out / "jobs.csv", index=False)
    g = t.groupby("name").agg(jobs=("job", "nunique"), tasks=("task", "size"), failed=("failed", "sum"),
                              task_hours=("hours", "sum")).round(2).sort_values("task_hours", ascending=False)
    g.to_csv(out / "job_names.csv")
    print(f"jobs from the logs ({len(t)} tasks): GPU-hours per job name (all tasks, failed ones included){chr(10)}{g}")


def exist(a, out: Path) -> None:
    rows = [json.loads(line) for line in open(a.costs, encoding="utf-8")]
    c = pd.DataFrame([r for r in rows if not r.get("smoke")])
    c["task"] = c.split.str.extract(r"^(\d_\d)")[0]
    spent = c.groupby(["approach", "task"]).gpu_h.sum().rename("all_logged_gpu_h")   # every setup and rerun
    # one pass of setup v3: the tuning file's trial seconds, the manifests' fold seconds
    tune, train, params = {}, {}, {}
    for f in Path(a.exist_runs).glob("*/tuning_*_e5.json"):
        j = json.load(open(f))
        task = f.name.split("_")[1] + "_" + f.name.split("_")[2]
        tune[(f.parent.name, task)] = sum(r["seconds"] for fo in j["folds"].values() for r in fo["trials"]) / 3600
    for man in Path(a.exist_runs).glob("*/*_seed*/manifest.json"):
        m = json.load(open(man))
        if len(m.get("folds", {})) == 5 and not man.parent.name.endswith("_smoke"):
            key = (m["approach"], m["task"])
            train.setdefault(key, []).append(sum(f["seconds"] for f in m["folds"].values()) / 3600)
            params[key] = int(np.mean([f["n_params"] for f in m["folds"].values()]))
    keys = sorted(set(tune) | set(train))
    t = pd.DataFrame([dict(approach=k[0], task=k[1], tune_h=tune.get(k, np.nan),
                           train_h_per_run=float(np.mean(train[k])) if k in train else np.nan,
                           seeds=len(train.get(k, [])), params=params.get(k, np.nan)) for k in keys])
    t = t.merge(spent.reset_index(), on=["approach", "task"], how="left")
    summ = Path(a.exist_results) / "summary.csv"
    if summ.is_file():
        s = pd.read_csv(summ)
        s = s[(s.subset == "all") & (s.hyper.astype(str) == a.exist_hyper)]
        icm = {(r.approach, r.task): r.icm_soft_norm_ens for r in s.itertuples()}
        t["icm_soft_norm"] = [icm.get((r.approach, r.task), np.nan) for r in t.itertuples()]
        t["vs_C1"] = [round(r.icm_soft_norm - icm[("C1", r.task)], 4) if ("C1", r.task) in icm else np.nan
                      for r in t.itertuples()]
    t = t.round(4).sort_values(["task", "approach"])
    t.to_csv(out / "exist_cost.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{chr(10)}EXIST: GPU-hours per approach and task{chr(10)}{t.to_string(index=False)}")


def ens_wf1(folder: Path) -> float:
    fs = [f for f in folder.glob("seed*.csv") if re.fullmatch(r"seed\d+\.csv", f.name)]
    ds = [pd.read_csv(f) for f in fs]
    pc = [c for c in ds[0].columns if c.startswith("p_")]
    p = np.mean([d[pc].to_numpy() for d in ds], 0)
    return float(f1_score(ds[0].y, p.argmax(1), average="weighted"))


def erc(a, out: Path) -> None:
    rows = []
    for ds_dir in sorted(Path(a.erc_runs).glob("*_test")):
        dataset = ds_dir.name.split("_")[0]
        for f in sorted(ds_dir.iterdir()):
            summ = f / "summary.json"
            if not f.is_dir():
                continue
            if summ.is_file():
                s = json.loads(summ.read_text(encoding="utf-8"))
                cs = [c for v in s.get("seeds", {}).values() for c in v.get("cost", [])]
                if not cs:
                    continue
                rows.append(dict(dataset=dataset, features=ds_dir.name[len(dataset) + 1:-5], run=f.name,
                                 seeds=len(s["seeds"]), params=cs[0]["params"],
                                 train_s=round(float(np.mean([c["train_s"] for c in cs])), 1),
                                 peak_mb=max(c["peak_mb"] or 0 for c in cs),
                                 infer_ms_per_dialogue=round(float(np.mean([c["infer_ms_per_dialogue"] for c in cs])), 2),
                                 wF1=round(100 * ens_wf1(f), 1)))
            elif f.name in ("C0x", "C4") or list(f.glob("seed*.json")):
                js = [json.loads(p.read_text(encoding="utf-8")) for p in f.glob("seed*.json")]
                rows.append(dict(dataset=dataset, features=ds_dir.name[len(dataset) + 1:-5], run=f.name,
                                 seeds=len([p for p in f.glob("seed*.csv") if re.fullmatch(r"seed\d+\.csv", p.name)]),
                                 train_s=round(60 * float(np.mean([j["minutes"] for j in js if "minutes" in j])), 1)
                                 if any("minutes" in j for j in js) else np.nan,
                                 wF1=round(100 * ens_wf1(f), 1)))
    t = pd.DataFrame(rows)
    c1 = {(r.dataset, r.features): r.wF1 for r in t.itertuples() if r.run == "C1_stuned"}
    t["vs_C1_same_features"] = [round(r.wF1 - c1[(r.dataset, r.features)], 1) if (r.dataset, r.features) in c1
                                else np.nan for r in t.itertuples()]
    t.to_csv(out / "erc_cost.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    print(f"{chr(10)}ERC: cost per run and score{chr(10)}{t.to_string(index=False)}")


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", action="store_true")
    ap.add_argument("--exist", action="store_true")
    ap.add_argument("--erc", action="store_true")
    ap.add_argument("--logs_dir", default="logs")
    ap.add_argument("--costs", default="outputs/costs.jsonl")
    ap.add_argument("--exist_runs", default="runs/graphs_v3")
    ap.add_argument("--exist_results", default="results/graphs_v3")
    ap.add_argument("--exist_hyper", default="tuned+e5", help="the summary.csv rows of setup v3")
    ap.add_argument("--erc_runs", default="runs/erc")
    ap.add_argument("--out", default="results/cost")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.logs:
        logs(a, out)
    if a.exist:
        exist(a, out)
    if a.erc:
        erc(a, out)


if __name__ == "__main__":
    main()
