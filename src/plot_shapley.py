"""Beeswarm figures of the EXIST Shapley values (exist_shapley.py output).

One dot per video, one row per player (node group); x = phi, the shift of the
predicted probability of the class from the base (hub only); colour = the
annotators' share of that class. Rows in the order of mean |phi| of the first
class drawn, the same order in every panel. Each row is labelled with its mean
|phi| and the ratio to the leave-one-out effect.

Usage:
    python src/plot_shapley.py --dir results/graphs_v3_shapley --approach W2 --task 3_1
    python src/plot_shapley.py --dir results/graphs_v3_shapley --approach W2 --task 3_2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
import pandas as pd                                                # noqa: E402
from matplotlib.colors import LinearSegmentedColormap              # noqa: E402

PLAYERS = ["TARGET", "MESSAGE", "SITUATION", "PEOPLE", "speech", "clip", "org"]
CMAP = LinearSegmentedColormap.from_list("div", ["#1757ac", "#a8a8a8", "#dc3c3d"])
INK, INK2, GRID = "#1a1a1a", "#666666", "#e7e7e7"


def swarm(x: np.ndarray, width: float, half: float = 0.42) -> np.ndarray:
    """y offsets: x quantised into bins of `width`, points of a bin stacked alternately up and
    down, one step apart; the step shrinks so that the fullest bin spans +-half."""
    y = np.zeros(len(x))
    b = np.round(x / width).astype(int)
    for v in np.unique(b):
        idx = np.where(b == v)[0]
        k = np.arange(len(idx))
        y[idx] = np.where(k % 2, 1, -1) * ((k + 1) // 2)
    return y * min(0.02, half / max(np.abs(y).max(), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/graphs_v3_shapley")
    ap.add_argument("--approach", default="W2")
    ap.add_argument("--task", default="3_1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = pd.read_csv(Path(a.dir) / f"phi_{a.approach}_{a.task}.csv", encoding="utf-8-sig")
    classes = list(dict.fromkeys(d["class"]))
    first = d[d["class"] == classes[0]]
    order = sorted(PLAYERS, key=lambda p: -first[f"phi_{p}"].abs().mean())
    lim = max(d[[f"phi_{p}" for p in PLAYERS]].abs().quantile(0.999).max(), 0.05) * 1.05
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, len(classes), figsize=(6.2 * len(classes), 5.2), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], classes):
        dc = d[d["class"] == c].sample(frac=1, random_state=0)       # draw order not by label
        for j, p in enumerate(order):
            x = dc[f"phi_{p}"].to_numpy()
            y = swarm(x, lim / 150) + j
            ax.scatter(x, y, c=dc.gold, cmap=CMAP, vmin=0, vmax=1, s=2.2, linewidths=0, alpha=0.8,
                       rasterized=True)
            ma, ml = np.abs(x).mean(), dc[f"loo_{p}"].abs().mean()
            ax.text(lim * 1.02, j, f"|φ| {ma:.3f}\n×{ma / ml:.1f} vs loo" if ml > 0 else f"|φ| {ma:.3f}",
                    va="center", ha="left", fontsize=7.5, color=INK2)
        ax.axvline(0, color="#c2c2c2", lw=0.8, zorder=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(range(len(order)), order)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.tick_params(axis="x", colors=INK2)
        base = dc.base.mean()
        ax.set_xlabel(f"φ: shift of P({c}) from the base (hub only, mean {base:.3f})", color=INK2)
        ax.set_title(f"{a.approach}, task {a.task.replace('_', '.')}, class {c}  ({len(dc)} videos, 5 seeds)",
                     fontsize=9.5, color=INK, loc="left")
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes[0].tolist(), fraction=0.025, pad=0.2 if len(classes) == 1 else 0.09)
    cb.set_label("annotators' share of the class", color=INK2)
    cb.outline.set_visible(False)
    out = Path(a.out or Path(a.dir) / f"beeswarm_{a.approach}_{a.task}.png")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
