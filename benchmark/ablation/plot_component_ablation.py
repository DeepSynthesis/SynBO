"""Plot clean component-wise ablation summary (macro mean bar + per-dataset dots).

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_component_ablation.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
ABL_DIR = BASE / "results/ablations"
OUT_DIR = BASE / "figures"
OUT_STEM = "component_ablation"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]

BLUE_DARK = "#2B7EB8"
ROSE_NEG = "#D53E50"
INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.0,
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

    df_ord = pd.read_csv(ABL_DIR / "05_interaction_order.csv").set_index("dataset").loc[DATASET_ORDER]
    df_w = pd.read_csv(ABL_DIR / "06_order_weights.csv").set_index("dataset").loc[DATASET_ORDER]
    df_ls = pd.read_csv(ABL_DIR / "07_lengthscale_granularity.csv").set_index("dataset").loc[DATASET_ORDER]
    df_yj = pd.read_csv(ABL_DIR / "04_output_transform.csv").set_index("dataset").loc[DATASET_ORDER]

    o3_vals = df_ord["diff_o3_minus_o2"].to_numpy(float).copy()
    o3_vals[DATASET_ORDER.index("Ir-Br")] = np.nan

    rows = [
        ("Order 1 only", df_ord["diff_o1_minus_o2"].to_numpy(float)),
        ("Order 3 (+3-way)", o3_vals),
        ("Block-isotropic", df_ls["diff_iso"].to_numpy(float)),
        ("Equal weights", df_w["diff_equal"].to_numpy(float)),
        ("Linear Z-score", -df_yj["diff_yj_minus_lin"].to_numpy(float)),
        (r"Frozen $d_{\mathrm{rms}}$", df_ls["diff_fix"].to_numpy(float)),
    ]

    # Deterministic small vertical offsets for 6 datasets
    offsets = np.array([-0.18, -0.11, -0.04, 0.04, 0.11, 0.18])

    fig, ax = plt.subplots(figsize=(4.25, 3.25))
    fig.subplots_adjust(left=0.285, right=0.865, top=0.805, bottom=0.155)

    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)
    ax.axvspan(0.0, 11.4, color=BLUE_DARK, alpha=0.045, zorder=0)

    for i, (_, vals) in enumerate(rows):
        mean_v = float(np.nanmean(vals))

        for j, v in enumerate(vals):
            if np.isnan(v):
                continue
            dot_col = BLUE_DARK if v >= 0 else ROSE_NEG
            ax.scatter(v, i + offsets[j], s=20, marker="o", facecolor=dot_col,
                       alpha=0.38, edgecolor="none", zorder=2)

        ax.plot([0.0, mean_v], [i, i], color=BLUE_DARK, lw=2.5,
                solid_capstyle="round", zorder=3)
        ax.scatter(mean_v, i, s=46, marker="D", facecolor=BLUE_DARK,
                   edgecolor="white", linewidth=0.65, zorder=5)

        ax.text(13.3, i, f"+{mean_v:.1f}", va="center", ha="right",
                fontsize=7.3, fontweight="bold", color=BLUE_DARK)

    ax.text(13.3, -0.66, "Mean", va="bottom", ha="right",
            fontsize=7.0, fontweight="bold", color="#475569")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-3.2, 11.2)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Δ experiments vs. SynBO", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)

    ax.text(0.0, 1.15, "Component ablation",
            transform=ax.transAxes, fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Line2D([], [], color=BLUE_DARK, lw=2.3, marker="D", markersize=5.0,
               markerfacecolor=BLUE_DARK, markeredgecolor="white", markeredgewidth=0.55,
               label="Macro mean"),
        Line2D([], [], ls="none", marker="o", markersize=4.4,
               markerfacecolor=BLUE_DARK, alpha=0.45, markeredgecolor="none",
               label="Datasets (>0)"),
        Line2D([], [], ls="none", marker="o", markersize=4.4,
               markerfacecolor=ROSE_NEG, alpha=0.45, markeredgecolor="none",
               label="(<0)"),
    ]
    ax.legend(handles=handles, ncols=3, loc="lower left", bbox_to_anchor=(-0.05, 1.00),
              columnspacing=0.7, handlelength=1.1, handletextpad=0.3, fontsize=6.7)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / OUT_STEM}.{{png,svg}}")


if __name__ == "__main__":
    main()
