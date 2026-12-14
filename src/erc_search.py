"""ERC, our tracks: the same random search for every approach, then the test.

One budget for all (erc_results.md, "Search with the loss as a setting: rules"):
16 trials per approach on dev, 3 seeds each, scored by the weighted F1 of the
3-seed ensemble; the best trial (ties: the lower number) runs once on test with
seeds 0-9 (folder <A>_stuned, weights saved).

  trial 0     W2's tuned trial t3 with plain cross-entropy and the approach's
              default settings
  trials 1-15 drawn once (numpy seed 2026, the same draws for every approach) from
              the shared grid (hidden, layers, dropout, feature dropout, lr, batch,
              weight decay) and the loss (ce, ce_w, focal, ce_swfc); the
              approach's own settings are drawn from its grid with numpy seed 2027
              (W2: window; W4: k and temperature; W5: block; B1 / B1N: k; B4: themes;
              W3 / W3rnd: the cap on the VLM's links; B3: candidates kept)

Dev: IEMOCAP = leave one session out on sessions 1-4; MELD = the release's dev
split (the epoch is chosen on 10 % of the training dialogues). Resumable: a
trial whose summary.json exists is read, not rerun.

--reuse: no search; the trial chosen by the search on --base_text's features
(<A>_search.json) runs unchanged with other inputs (--extra, e.g. MoCap or the
contextual text): 3 seeds on dev with --dev (tag _sdev<suffix>) and 10 seeds on
test (tag _stuned<suffix>) unless --no_test.

Usage:
    python src/erc_search.py --dataset iemocap --approach W4 --wavlm_layer 17
    python src/erc_search.py --dataset meld --approach W4 --wavlm_layer 9
    python src/erc_search.py --dataset iemocap --approach W2 --wavlm_layer 17 --reuse         --extra "--mocap stat --mods t a m" --dev --no_test --suffix _mtam
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import require, setup_stdout

GRID = dict(hidden=[128, 256, 512], layers=[1, 2, 3], dropout=[0.1, 0.3, 0.5], feat_dropout=[0.0, 0.2, 0.4],
            lr=[3e-4, 1e-3, 3e-3], batch=[4, 8, 16], weight_decay=[0.01, 0.1])
LOSSES = ["ce", "ce_w", "focal", "ce_swfc"]
T3 = dict(hidden=512, layers=1, dropout=0.5, feat_dropout=0.2, lr=3e-4, batch=4, weight_decay=0.01, loss="ce")
SPEC = {"W2": dict(window=[5, 10, 20]), "W4": dict(w4_k=[5, 10, 20], w4_tau=[0.05, 0.1, 0.5]),
        "W5": dict(hyper_block=[3, 5, 10]), "B1": dict(nbr_k=[3, 5, 10, 20]), "B1N": dict(nbr_k=[3, 5, 10, 20]),
        "B4": dict(n_themes=[8, 16, 32]), "W3": dict(w3_cap=[5, 10]), "W3rnd": dict(w3_cap=[5, 10]),
        "B3": dict(keep_k=[5, 10, 20])}
SPEC_DEFAULT = dict(window=10, w4_k=10, w4_tau=0.1, hyper_block=5, nbr_k=5, n_themes=16, w3_cap=10, keep_k=10)


def trials(approach: str, n: int) -> list[dict]:
    rng, rng2 = np.random.default_rng(2026), np.random.default_rng(2027)
    out = [dict(T3)]
    for _ in range(n - 1):
        t = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        t["loss"] = LOSSES[rng.integers(len(LOSSES))]
        out.append(t)
    spec = SPEC.get(approach, {})
    for i, t in enumerate(out):
        for k, v in spec.items():
            t[k] = SPEC_DEFAULT[k] if i == 0 else v[rng2.integers(len(v))]
    return out


def args_of(t: dict) -> list[str]:
    return [x for k, v in t.items() for x in (f"--{k}", str(v))]


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["iemocap", "meld"])
    ap.add_argument("--approach", required=True)
    ap.add_argument("--wavlm_layer", type=int, required=True)
    ap.add_argument("--text", default="robertaft")
    ap.add_argument("--n_trials", type=int, default=16)
    ap.add_argument("--out_root", default="runs/erc")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="run the chosen trial of --base_text's search, no search")
    ap.add_argument("--base_text", default="robertaft", help="--reuse: the features the search ran on")
    ap.add_argument("--extra", default="", help="--reuse: more erc_train.py arguments, one string")
    ap.add_argument("--suffix", default="", help="--reuse: appended to the run tags")
    ap.add_argument("--dev", action="store_true", help="--reuse: also 3 seeds on dev")
    ap.add_argument("--n_test_seeds", type=int, default=10, help="seeds 0..n-1 on test (search and --reuse)")
    ap.add_argument("--views", default=None, help="--reuse: no training; the chosen trial's saved test weights "
                    "(_stuned, seeds 0-4) write the edges they use to this folder (erc_train.py --views)")
    a = ap.parse_args()
    setup = "seven" if a.dataset == "meld" else "six"
    base = ["--approach", a.approach, "--features", "ours", "--dataset", a.dataset, "--setup", setup, "--text", a.text,
            "--audio", "wavlm", "--wavlm_layer", str(a.wavlm_layer), "--out_root", a.out_root]
    dev_dir = Path(a.out_root) / f"{a.dataset}_ours_{a.text}_wavlm{a.wavlm_layer}_{setup}"
    if a.reuse:
        src = Path(a.out_root) / f"{a.dataset}_ours_{a.base_text}_wavlm{a.wavlm_layer}_{setup}" /             f"{a.approach}_search.json"
        require(src.is_file(), f"{src} exists (the search ran)")
        chosen = {k: v for k, v in json.loads(src.read_text(encoding="utf-8"))["chosen"].items()
                  if k not in ("trial", "wF1")}
        cmd = [sys.executable, "src/erc_train.py", *base, *args_of(chosen), *shlex.split(a.extra)]
        print(f"reuse {src}: {json.dumps(chosen)} {a.extra}", flush=True)
        if a.views:
            subprocess.run([*cmd, "--seeds", "0", "1", "2", "3", "4", "--tag", "_stuned", "--test", "--views", a.views],
                           check=True)
            return
        if a.dev:
            subprocess.run([*cmd, "--seeds", "0", "1", "2", "--tag", f"_sdev{a.suffix}"], check=True)
        if not a.no_test:
            subprocess.run([*cmd, "--seeds", *map(str, range(a.n_test_seeds)), "--tag", f"_stuned{a.suffix}", "--test",
                            "--save_models"], check=True)
        return
    rows = []
    for k, t in enumerate(trials(a.approach, a.n_trials)):
        summ = dev_dir / f"{a.approach}_s{k}" / "summary.json"
        if not summ.is_file():
            cmd = [sys.executable, "src/erc_train.py", *base, *args_of(t), "--seeds", "0", "1", "2", "--tag", f"_s{k}"]
            print(f"trial {k}: {json.dumps(t)}", flush=True)
            subprocess.run(cmd, check=True)
        s = json.loads(summ.read_text(encoding="utf-8"))
        require(len(s["seeds"]) == 3, f"{summ}: 3 seeds", found=len(s["seeds"]))
        rows.append(dict(trial=k, wF1=s["ensemble"]["wF1"], **t))
        print(f"trial {k}: dev wF1 {s['ensemble']['wF1']:.4f}", flush=True)
    best = max(rows, key=lambda r: (r["wF1"], -r["trial"]))
    chosen = {k: v for k, v in best.items() if k not in ("trial", "wF1")}
    print(f"chosen trial {best['trial']} (dev wF1 {best['wF1']:.4f}): {json.dumps(chosen)}", flush=True)
    (dev_dir / f"{a.approach}_search.json").write_text(json.dumps({"rows": rows, "chosen": best}, indent=1) + "\n",
                                                        encoding="utf-8")
    if not a.no_test:
        subprocess.run([sys.executable, "src/erc_train.py", *base, *args_of(chosen), "--seeds", *map(str, range(a.n_test_seeds)),
                        "--tag", "_stuned", "--test", "--save_models"], check=True)


if __name__ == "__main__":
    main()
