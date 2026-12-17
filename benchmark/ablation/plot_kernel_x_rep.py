"""Plot 2x2 Kernel Structure x Input Representation causal ablation across 6 datasets.

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_kernel_x_rep.py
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
DATA_CSV = BASE / "results/ablations/01_kernel_x_rep.csv"
OUT_DIR = BASE / "figures"
OUT_STEM = "kernel_x_rep"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
DATASET_LABELS = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "C–H arylation",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye lasers",
}

BLUE = "#2B7EB8"
PURPLE = "#5E4FA2"
PALE_BLUE = "#CFE3F1"
INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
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

    df = pd.read_csv(DATA_CSV).set_index("dataset").loc[DATASET_ORDER].reset_index()

    saved_desc = -df["diff_desc"].to_numpy(dtype=float)
    saved_oh = -df["diff_oh"].to_numpy(dtype=float)

    y_pos = np.arange(len(DATASET_ORDER), dtype=float)
    dy = 0.16

    fig, ax = plt.subplots(figsize=(4.15, 3.25))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.81, bottom=0.155)

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)
    ax.axvspan(0.0, 20.5, color=PALE_BLUE, alpha=0.22, zorder=0)

    for i in range(len(DATASET_ORDER)):
        if i % 2 == 1:
            ax.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)

        y_d = i - dy
        ax.plot([0.0, saved_desc[i]], [y_d, y_d], color=BLUE, lw=2.0, solid_capstyle="round", zorder=3)
        ax.scatter(saved_desc[i], y_d, s=40, marker="o", facecolor=BLUE,
                   edgecolor="white", linewidth=0.55, zorder=5)
        ax.text(saved_desc[i] + 0.5, y_d, f"+{saved_desc[i]:.1f}",
                va="center", ha="left", fontsize=6.9, fontweight="bold", color=BLUE)

        y_o = i + dy
        ax.plot([0.0, saved_oh[i]], [y_o, y_o], color=PURPLE, lw=1.75, solid_capstyle="round", zorder=3)
        ax.scatter(saved_oh[i], y_o, s=34, marker="s", facecolor=PURPLE,
                   edgecolor="white", linewidth=0.55, zorder=5)
        ax.text(saved_oh[i] + 0.5, y_o, f"+{saved_oh[i]:.1f}",
                va="center", ha="left", fontsize=6.8, color=PURPLE)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DATASET_LABELS[k] for k in DATASET_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(-1.0, 19.6)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_xlabel("Experiments saved by SynBO", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    ax.text(0.0, 1.15, "Kernel × representation",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Line2D([], [], color=BLUE, lw=2.0, marker="o", markersize=5.0,
               markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5,
               label="Descriptors"),
        Line2D([], [], color=PURPLE, lw=1.75, marker="s", markersize=4.6,
               markerfacecolor=PURPLE, markeredgecolor="white", markeredgewidth=0.5,
               label="One-hot"),
    ]
    ax.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.00),
              columnspacing=1.2, handlelength=1.5, handletextpad=0.45)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / OUT_STEM}.{{png,svg}}")


if __name__ == "__main__":
    main()
