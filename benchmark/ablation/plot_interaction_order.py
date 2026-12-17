"""Plot interaction-order ablation (Order-1 and Order-3 relative to locked Order-2).

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_interaction_order.py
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
DATA_CSV = BASE / "results/ablations/05_interaction_order.csv"
OUT_DIR = BASE / "figures"
OUT_STEM = "interaction_order"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
DATASET_LABELS = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "C–H arylation",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye lasers",
}

PURPLE = "#5E4FA2"
RED = "#C93B4E"
RED_PALE = "#F4CDD2"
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
        "legend.fontsize": 7.1,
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
    d1 = df["diff_o1_minus_o2"].to_numpy(dtype=float)
    d3 = df["diff_o3_minus_o2"].to_numpy(dtype=float)

    y_pos = np.arange(len(DATASET_ORDER), dtype=float)
    dy = 0.16

    fig, ax = plt.subplots(figsize=(4.15, 3.25))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.81, bottom=0.155)

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)
    ax.axvspan(0.0, 12.8, color=RED_PALE, alpha=0.22, zorder=0)

    for i, ds in enumerate(DATASET_ORDER):
        if i % 2 == 1:
            ax.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)

        y1 = i - dy
        ax.plot([0.0, d1[i]], [y1, y1], color=PURPLE, lw=1.9, solid_capstyle="round", zorder=3)
        ax.scatter(d1[i], y1, s=38, marker="o", facecolor=PURPLE,
                   edgecolor="white", linewidth=0.55, zorder=5)
        ax.text(d1[i] + 0.4, y1, f"+{d1[i]:.1f}", va="center", ha="left",
                fontsize=6.8, fontweight="bold", color=PURPLE)

        y3 = i + dy
        if ds != "Ir-Br":
            ax.plot([0.0, d3[i]], [y3, y3], color=RED, lw=1.75, solid_capstyle="round", zorder=3)
            ax.scatter(d3[i], y3, s=34, marker="D", facecolor=RED,
                       edgecolor="white", linewidth=0.55, zorder=5)
            sign = "+" if d3[i] >= 0 else "−"
            if d3[i] >= 0:
                ax.text(d3[i] + 0.4, y3, f"{sign}{abs(d3[i]):.1f}", va="center", ha="left",
                        fontsize=6.8, color=RED)
            else:
                ax.text(d3[i] - 0.4, y3, f"{sign}{abs(d3[i]):.1f}", va="center", ha="right",
                        fontsize=6.8, color=RED)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DATASET_LABELS[k] for k in DATASET_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(-4.3, 13.0)
    ax.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("Δ experiments vs. Order-2", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    ax.text(0.0, 1.15, "Interaction order",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Line2D([], [], color=PURPLE, lw=1.9, marker="o", markersize=4.8,
               markerfacecolor=PURPLE, markeredgecolor="white", markeredgewidth=0.5,
               label="Order-1"),
        Line2D([], [], color=RED, lw=1.75, marker="D", markersize=4.4,
               markerfacecolor=RED, markeredgecolor="white", markeredgewidth=0.5,
               label="Order-3"),
    ]
    ax.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.00),
              columnspacing=1.4, handlelength=1.5, handletextpad=0.45)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / OUT_STEM}.{{png,svg}}")


if __name__ == "__main__":
    main()
