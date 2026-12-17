"""Plot unseen-component transfer: offline zero-shot ranking and closed-loop transfer BO.

Outputs two standalone panels in the red-blue-purple palette with minimal text:
  - unseen_transfer_zeroshot.{png,svg}
  - unseen_transfer_bo.{png,svg}

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_unseen_transfer.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
TRANSFER_DIR = BASE / "results/transfer"
OUT_DIR = BASE / "figures"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
DATASET_LABELS = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "CHA",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye\nlasers",
}
DATASET_LABELS_LONG = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "C–H arylation",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye lasers",
}

BLUE = "#2B7EB8"
BLUE_LIGHT = "#CFE3F1"
PURPLE = "#5E4FA2"
PURPLE_LIGHT = "#DFD5F2"
PURPLE_MED = "#9E8EC8"
RED = "#C93B4E"
RED_MED = "#DF7A87"
INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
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


def plot_zeroshot() -> None:
    df = pd.read_csv(TRANSFER_DIR / "offline_summary.csv").set_index("dataset").loc[DATASET_ORDER].reset_index()

    x = np.arange(len(DATASET_ORDER), dtype=float)
    w = 0.25

    fig, ax = plt.subplots(figsize=(4.35, 3.25))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.78, bottom=0.155)

    ceil = df["indomain_synbo_desc"].to_numpy(float)
    syn = df["unseen_synbo_desc"].to_numpy(float)
    std = df["unseen_std_desc"].to_numpy(float)

    ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=2)

    ax.bar(x - w, ceil, width=w, color=PURPLE_LIGHT, edgecolor="white", linewidth=0.6, zorder=3)
    ax.bar(x, syn, width=w, color=BLUE, edgecolor="white", linewidth=0.6, zorder=4)
    ax.bar(x + w, std, width=w, color=RED_MED, edgecolor="white", linewidth=0.6, zorder=3)

    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for i in range(len(DATASET_ORDER)):
        val = syn[i]
        if val >= 0:
            y_txt = max(syn[i], std[i]) + 0.018 if std[i] > syn[i] + 0.01 else syn[i] + 0.018
            ax.text(x[i], y_txt, f"{val:.2f}", ha="center", va="bottom",
                    fontsize=6.5, fontweight="bold", color=BLUE, path_effects=halo, zorder=6)
        else:
            ax.text(x[i], val - 0.018, f"−{abs(val):.2f}", ha="center", va="top",
                    fontsize=6.5, color=RED, zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[k] for k in DATASET_ORDER])
    ax.set_xlim(-0.58, len(DATASET_ORDER) - 0.42)
    ax.set_ylim(-0.13, 0.80)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Within-context Spearman ρ", labelpad=4)

    ax.text(0.0, 1.19, "Zero-shot unseen transfer",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Patch(facecolor=PURPLE_LIGHT, edgecolor="white", label="In-domain ceiling"),
        Patch(facecolor=BLUE, edgecolor="white", label="SynBO unseen"),
        Patch(facecolor=RED_MED, edgecolor="white", label="SynBO (std) unseen"),
        Line2D([], [], color="#334155", ls="--", lw=0.85, label="One-hot (0.0)"),
    ]
    ax.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.00),
              columnspacing=1.0, handlelength=1.25, handletextpad=0.4, labelspacing=0.28)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"unseen_transfer_zeroshot.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'unseen_transfer_zeroshot'}.{{png,svg}}")


def plot_closed_loop_bo() -> None:
    df = pd.read_csv(TRANSFER_DIR / "bo_summary.csv").set_index("dataset").loc[DATASET_ORDER].reset_index()

    syn = df["synbo_desc_mean"].to_numpy(float)
    std = df["std_desc_mean"].to_numpy(float)

    y_pos = np.arange(len(DATASET_ORDER), dtype=float)

    fig, ax = plt.subplots(figsize=(4.15, 3.25))
    fig.subplots_adjust(left=0.24, right=0.955, top=0.81, bottom=0.155)

    for i in range(len(DATASET_ORDER)):
        if i % 2 == 1:
            ax.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)

        diff = std[i] - syn[i]
        seg_col = BLUE if diff >= 0 else RED
        ax.plot([syn[i], std[i]], [i, i], color=seg_col, lw=2.0, alpha=0.85, zorder=2)

        ax.scatter(std[i], i, s=38, marker="s", facecolor=PURPLE_MED,
                   edgecolor="white", linewidth=0.55, zorder=4)
        ax.scatter(syn[i], i, s=44, marker="o", facecolor=BLUE,
                   edgecolor="white", linewidth=0.55, zorder=5)

        sign = "+" if diff >= 0 else "−"
        ax.text(max(syn[i], std[i]) + 1.15, i, f"{sign}{abs(diff):.1f}",
                va="center", ha="left", fontsize=6.9,
                fontweight="bold" if diff >= 0 else "normal",
                color=BLUE if diff >= 0 else RED)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DATASET_LABELS_LONG[k] for k in DATASET_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 41)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Experiments in unseen subspace", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    ax.text(0.0, 1.15, "Closed-loop unseen transfer BO",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Line2D([], [], color=BLUE, ls="none", marker="o", markersize=5.2,
               markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5,
               label="SynBO"),
        Line2D([], [], color=PURPLE_MED, ls="none", marker="s", markersize=4.8,
               markerfacecolor=PURPLE_MED, markeredgecolor="white", markeredgewidth=0.5,
               label="SynBO (std)"),
    ]
    ax.legend(handles=handles, ncols=2, loc="lower left", bbox_to_anchor=(-0.02, 1.00),
              columnspacing=1.2, handlelength=1.0, handletextpad=0.4)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"unseen_transfer_bo.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'unseen_transfer_bo'}.{{png,svg}}")


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_zeroshot()
    plot_closed_loop_bo()


if __name__ == "__main__":
    main()
