"""EAV: per-fold tuning, then the chosen trial with 5 seeds (eav_results.md).

For each fold: trials 0-15 with seed 42 (trial 0 = the default settings, 1-15
drawn once, the same for every approach; W4 and B* also get their own
parameter, cycled), the best by validation weighted F1 (ties: the lower
number), then that trial with seeds 42-46. Resumable: a run whose file exists
is not repeated. Only validation scores are read or printed.

The folder name says what the run is: <approach> plus _<only>, _<eeg>,
_<audio>, _listen, _subj, _p2 for whatever differs from the main setup.

Output: runs/eav/<name>_s<k>/f<ij>_s42.npz (trials) and
runs/eav/<name>_tuned/f<ij>_trial.json, f<ij>_s<seed>.npz (the chosen one).
--replica: no trials; each fold's chosen settings again with seeds 47-51 into
runs/eav/<name>_rep (the noise floor of eav_report.py).

Usage:
    python src/eav_tune.py --approach W2 --folds 0 1 2 3 4
    python src/eav_tune.py --approach C5 --only eeg --ablate --folds 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import eav_graphs as eg
import eav_neighbors as en
from common import require, setup_stdout
from eav_splits import fold
from eav_train import fold_batcher, prepare, run_fold, save_run

DEFAULT = dict(hidden=256, layers=2, dropout=0.3, feat_dropout=0.2, lr=1e-3, batch=128, weight_decay=0.01, loss="ce")
GRID = dict(hidden=[128, 256, 512], layers=[1, 2, 3], dropout=[0.1, 0.3, 0.5], feat_dropout=[0.0, 0.2, 0.4],
            lr=[3e-4, 1e-3, 3e-3], batch=[64, 128, 256], weight_decay=[0.01, 0.1], loss=["ce", "focal", "ce_swfc"])
OWN = {"W4": ("w4_k", [4, 2, 8, 16]), "B1": ("nbr_k", [5, 10, 20, 3]), "B1N": ("nbr_k", [5, 10, 20, 3]),
       "B3": ("keep_k", [10, 5, 20, 3]), "B4": ("n_themes", [16, 8, 32, 64])}
B3_POOL = 50
SEEDS = [42, 43, 44, 45, 46]
REP_SEEDS = [47, 48, 49, 50, 51]


def trials(n: int = 16, approach: str = "") -> list[dict]:
    rng = np.random.default_rng(2026)
    out = [dict(DEFAULT)]
    for _ in range(n - 1):
        out.append({k: v[rng.integers(len(v))] for k, v in GRID.items()})
    if approach in OWN:
        key, values = OWN[approach]
        out = [{**t, key: values[j % len(values)]} for j, t in enumerate(out)]
    return out


def neighbour_setup(approach: str, batcher, meta, labels, parts):
    """B*: a function that puts the aux nodes of one trial on the batcher and returns their feature width."""
    vec = en.vectors({t: v.cpu().numpy() for t, v in batcher.x.items()})
    subject, dgroup = meta.subject.to_numpy(), meta.dgroup.to_numpy()
    pool = np.flatnonzero(parts["train"])
    if approach != "B4":
        idx, sim = en.knn(vec, pool, subject, dgroup, B3_POOL)
        require(bool(parts["train"][idx].all()), "neighbours are training segments")
        label = np.eye(5, dtype=np.float32)[labels] * (approach != "B1N")
        table = np.concatenate([vec, label], 1).astype(np.float32)
    cache = {}

    def setup(hp: dict) -> int:
        if approach == "B4":
            k = hp["n_themes"]
            if k not in cache:
                cache[k] = en.theme_table(vec, labels, pool, subject, dgroup, k)
            n = len(labels)
            batcher.set_nb(cache[k], np.arange(n)[:, None], np.ones((n, 1), np.float32))
            return cache[k].shape[1]
        k = B3_POOL if approach == "B3" else hp["nbr_k"]
        batcher.set_nb(table, idx[:, :k], sim[:, :k], vec if approach == "B3" else None)
        return table.shape[1]

    return setup


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=eg.APPROACHES)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(30)))
    ap.add_argument("--eeg", default="eeg", help="chosen on validation: DE, mastoid reference")
    ap.add_argument("--audio", default="prosody", help="prosody, wavlm<layer>, or auto (the best of runs/eav/C1_sel<layer>)")
    ap.add_argument("--only", default=None, choices=["eeg", "face", "pro"])
    ap.add_argument("--task", default="speak", choices=["speak", "listen"])
    ap.add_argument("--zero", default="calib", choices=["calib", "subject"])
    ap.add_argument("--protocol", default="main", choices=["main", "p2"])
    ap.add_argument("--ablate", action="store_true", help="the chosen runs also test with one EEG band removed")
    ap.add_argument("--n_trials", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--features", default="outputs/eav/features")
    ap.add_argument("--splits", default="outputs/eav/eav_splits.csv")
    ap.add_argument("--out_root", default="runs/eav")
    ap.add_argument("--replica", action="store_true")
    a = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.audio == "auto":      # the WavLM layer with the best mean validation score of C1's default settings
        val = {}
        for d in sorted(Path(a.out_root).glob("C1_sel*")):
            files = sorted(d.glob("f??_s42.npz"))
            require(len(files) == 30, f"{d.name}: folds", 30, len(files))
            val[d.name[len("C1_sel"):]] = float(np.mean([np.load(f)["val_wF1"] for f in files]))
        require(len(val) > 0, "layer selection runs exist")
        a.audio = "wavlm" + max(val, key=val.get)
        print("WavLM layers, validation:", {k: round(v, 4) for k, v in val.items()}, "->", a.audio, flush=True)
    meta, centred, edges, labels = prepare(a.approach, a.eeg, a.zero, a.features, a.splits, a.only, a.task, a.audio)
    dims = {t: v.shape[-1] for t, v in centred.items()}
    name = a.approach + "".join(f"_{v}" for v, default in ((a.only, None), (a.eeg, "eeg"), (a.audio, "prosody"),
                                (a.task, "speak"), ({"subject": "subj"}.get(a.zero, a.zero), "calib"),
                                (a.protocol, "main")) if v != default)
    groups = en.groups(meta, "R" if a.approach[0] == "R" else "V") if a.approach in eg.CONTEXT else None
    n_folds = 30 if a.protocol == "main" else 6
    root = Path(a.out_root)
    tuned = root / f"{name}_tuned"
    tuned.mkdir(parents=True, exist_ok=True)
    extra = dict(epochs=a.epochs, patience=a.patience, approach=a.approach)
    for f in [f for f in a.folds if f < n_folds]:
        i, j = (f // 5, f % 5) if a.protocol == "main" else (f, 0)
        cell = f"f{i}{j}"
        parts = fold(meta, i, j, a.protocol)
        batcher = fold_batcher(centred, parts, edges, device, groups)
        setup = neighbour_setup(a.approach, batcher, meta, labels, parts) if a.approach in eg.BETWEEN else None

        def run(hp: dict, path: Path, seed: int, ablate: bool = False) -> float:
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                if setup is not None:
                    hp = {**hp, "aux_dim": setup(hp)}
                save_run(path, run_fold(batcher, labels, parts, dims, {**hp, **extra}, seed, device, ablate))
            with np.load(path) as z:
                return float(z["val_wF1"])

        if a.replica:
            chosen = json.loads((tuned / f"{cell}_trial.json").read_text(encoding="utf-8"))
            hp = {k: v for k, v in chosen.items() if k not in ("trial", "val_wF1", "scores")}
            for s in REP_SEEDS:
                score = run(hp, root / f"{name}_rep" / f"{cell}_s{s}.npz", s)
                print(f"{name}_rep {cell} trial {chosen['trial']} seed {s}: val wF1 {score:.4f}", flush=True)
            continue
        scores = []
        for k, t in enumerate(trials(a.n_trials, a.approach)):
            scores.append(run(t, root / f"{name}_s{k}" / f"{cell}_s42.npz", 42))
            print(f"{name} {cell} trial {k}: val wF1 {scores[-1]:.4f}", flush=True)
        require(len(scores) == a.n_trials, "a score per trial", a.n_trials, len(scores))
        best = int(np.argmax(scores))
        chosen = trials(a.n_trials, a.approach)[best]
        (tuned / f"{cell}_trial.json").write_text(json.dumps({"trial": best, "val_wF1": scores[best],
                                                              "scores": scores, **chosen}) + "\n", encoding="utf-8")
        for s in SEEDS:
            score = run(chosen, tuned / f"{cell}_s{s}.npz", s, a.ablate)
            print(f"{name} {cell} chosen trial {best} seed {s}: val wF1 {score:.4f}", flush=True)


if __name__ == "__main__":
    main()
