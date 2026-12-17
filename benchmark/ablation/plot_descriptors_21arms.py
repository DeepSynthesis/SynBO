"""Plot 21-arm cross-descriptor generalization (SynBO vs. matched SynBO-std).

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_descriptors_21arms.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "results/ablations/02_descriptors_21arms.csv"
OUT_DIR = BASE / "figures"
OUT_STEM = "descriptors_21arms"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
DATASET_SHORT = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "CHA",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye",
}

BLUE = "#2B7EB8"
PALE_BLUE = "#CFE3F1"
PURPLE = "#5E4FA2"
RED = "#C93B4E"
INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.9,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": "#262626",
        "ytick.color": "#262626",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CSV)
    df = pd.concat([df[df["dataset"] == ds] for ds in DATASET_ORDER], ignore_index=True)

    n_arms = len(df)
    y_pos = np.arange(n_arms, dtype=float)
    saved = -df["diff"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(4.65, 5.05))
    fig.subplots_adjust(left=0.31, right=0.96, top=0.875, bottom=0.10)

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)
    ax.axvspan(0.0, 22.0, color=PALE_BLUE, alpha=0.20, zorder=0)

    cur = 0
    for g_idx, ds in enumerate(DATASET_ORDER):
        cnt = int((df["dataset"] == ds).sum())
        if g_idx % 2 == 1:
            ax.axhspan(cur - 0.5, cur + cnt - 0.5, color="#F8FAFC", zorder=0)
        if g_idx > 0:
            ax.axhline(cur - 0.5, color="#E2E8F0", linewidth=0.6, zorder=1)
        cur += cnt

    ylabels = []
    for i, row in df.iterrows():
        is_main = bool(row["is_main"])
        is_oh = row["descriptor"].lower() == "one-hot"
        val = saved[i]

        if is_main:
            col, mk = BLUE, "o"
        elif is_oh:
            col, mk = RED, "s"
        else:
            col, mk = PURPLE, "D"

        ax.plot([0.0, val], [i, i], color=col, lw=1.75 if is_main else 1.45,
                solid_capstyle="round", zorder=3)
        ax.scatter(val, i, s=34 if is_main else 28, marker=mk, facecolor=col,
                   edgecolor="white", linewidth=0.45, zorder=5)

        if val >= 0:
            ax.text(val + 0.5, i, f"+{val:.1f}", va="center", ha="left",
                    fontsize=6.5, fontweight="bold" if is_main else "normal", color=col)
        else:
            ax.text(val - 0.5, i, f"−{abs(val):.1f}", va="center", ha="right",
                    fontsize=6.5, color=col)

        desc_clean = row["descriptor"].replace(" (main)", "")
        ylabels.append(f"{DATASET_SHORT[row['dataset']]} · {desc_clean}")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels)
    for tick, is_m in zip(ax.get_yticklabels(), df["is_main"].tolist()):
        if is_m:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.invert_yaxis()
    ax.set_xlim(-3.8, 21.6)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Experiments saved by SynBO", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    ax.text(0.0, 1.095, "Cross-descriptor generalization",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Line2D([], [], color=BLUE, lw=1.75, marker="o", markersize=4.6,
               markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.45,
               label="Primary"),
        Line2D([], [], color=PURPLE, lw=1.45, marker="D", markersize=4.2,
               markerfacecolor=PURPLE, markeredgecolor="white", markeredgewidth=0.45,
               label="Alternative"),
        Line2D([], [], color=RED, lw=1.45, marker="s", markersize=4.2,
               markerfacecolor=RED, markeredgecolor="white", markeredgewidth=0.45,
               label="One-hot"),
    ]
    ax.legend(handles=handles, ncols=3, loc="lower left", bbox_to_anchor=(-0.03, 1.008),
              columnspacing=1.0, handlelength=1.25, handletextpad=0.38)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / OUT_STEM}.{{png,svg}}")


if __name__ == "__main__":
    main()
