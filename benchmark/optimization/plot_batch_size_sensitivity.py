"""Plot batch-size sensitivity across q in {1, 2, 5} (budget = 100) for all six benchmarks.

Run from the repository root after activating .venv:
    source .venv/bin/activate
    python benchmark/optimization/plot_batch_size_sensitivity.py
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

OPT_DIR = Path(__file__).resolve().parent
OUT_DIR = OPT_DIR / "figures"

C_SYNBO = "#2B7EB8"
C_SYNBO_DARK = "#174B73"
C_STD = "#78BBE4"
C_BODI = "#389B70"
C_RANDOM = "#4B4B4B"
C_DARK = "#1A1A1A"
C_GRID = "#ECEFF3"

METHOD_STYLE = {
    "SynBO": dict(color=C_SYNBO, lw=2.1, marker="o", ms=5.0, zorder=10, label="SynBO"),
    "SynBO (std)": dict(color=C_STD, lw=1.6, marker="s", ms=4.8, zorder=9, label="SynBO (std)"),
    "BODi": dict(color=C_BODI, lw=1.45, marker="^", ms=4.8, zorder=8, label="BODi"),
    "Random": dict(color=C_RANDOM, lw=1.25, marker="d", ms=4.5, zorder=1, label="Random"),
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.4,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "text.color": C_DARK,
        "axes.labelcolor": C_DARK,
        "xtick.color": "#262626",
        "ytick.color": "#262626",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0,
            fontweight="bold", color="#111111", va="bottom", ha="left")


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_main = pd.read_csv(OPT_DIR / "results/main/campaigns.csv.gz")
    df_main = df_main[(df_main["representation"] != "onehot") & (df_main["method"].isin(["SynBO", "SynBO-std", "BODi", "Random"]))].copy()
    df_main["q"] = 2
    df_bs = pd.read_csv(OPT_DIR / "results/batch_size_study/campaigns.csv.gz")
    df_all = pd.concat([
        df_bs[["dataset", "method", "q", "capped_experiments", "hit"]],
        df_main[["dataset", "method", "q", "capped_experiments", "hit"]],
    ], ignore_index=True)
    df_all["method"] = df_all["method"].replace({"SynBO-std": "SynBO (std)"})

    datasets = [
        ("B-H", "a", "B–H coupling"),
        ("Suzuki", "b", "Suzuki coupling"),
        ("CHA", "c", "C–H arylation"),
        ("Ir-Br", "d", "Ir–Br dehalogenation"),
        ("TrpB", "e", "TrpB fitness"),
        ("dye_lasers", "f", "Dye lasers"),
    ]
    methods = ["SynBO", "SynBO (std)", "BODi", "Random"]
    qs = [1, 2, 5]
    x_pos = np.array([0, 1, 2])

    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.1))
    axes_flat = axes.ravel()

    for idx, (ds, lbl, title) in enumerate(datasets):
        ax = axes_flat[idx]
        sub = df_all[df_all["dataset"] == ds]
        for m in methods:
            vals = [sub[(sub["method"] == m) & (sub["q"] == q)]["capped_experiments"].mean() for q in qs]
            st = METHOD_STYLE[m]
            ax.plot(x_pos, vals, color=st["color"], lw=st["lw"], ls="-", marker=st["marker"],
                    ms=st["ms"], mec="white", mew=0.45, zorder=st["zorder"])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["q = 1", "q = 2", "q = 5"])
        ax.set_xlim(-0.25, 2.25)
        ax.set_ylim(10, 98)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
        add_panel_label(ax, lbl)
        if idx in (0, 4):
            ax.set_ylabel("Mean experiments")

    ax_g = axes_flat[6]
    for m in methods:
        vals = [
            np.mean([df_all[(df_all["dataset"] == ds) & (df_all["method"] == m) & (df_all["q"] == q)]["capped_experiments"].mean()
                     for ds, _, _ in datasets])
            for q in qs
        ]
        st = METHOD_STYLE[m]
        ax_g.plot(x_pos, vals, color=st["color"], lw=st["lw"], ls="-", marker=st["marker"],
                  ms=5.2, mec="white", mew=0.45, zorder=st["zorder"])
        if m == "SynBO":
            for xp, yv in zip(x_pos, vals):
                ax_g.annotate(f"{yv:.1f}", (xp, yv), textcoords="offset points", xytext=(0, -12),
                              ha="center", fontsize=7.3, fontweight="bold", color=C_SYNBO_DARK)
    ax_g.set_xticks(x_pos)
    ax_g.set_xticklabels(["q = 1", "q = 2", "q = 5"])
    ax_g.set_xlim(-0.25, 2.25)
    ax_g.set_ylim(15, 85)
    ax_g.set_yticks([20, 40, 60, 80])
    ax_g.set_title("Six-dataset macro mean", loc="left", fontweight="bold", pad=5)
    ax_g.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
    add_panel_label(ax_g, "g")

    ax_h = axes_flat[7]
    for m in methods:
        rates = [
            100.0 * np.mean([df_all[(df_all["dataset"] == ds) & (df_all["method"] == m) & (df_all["q"] == q)]["hit"].astype(bool).mean()
                             for ds, _, _ in datasets])
            for q in qs
        ]
        st = METHOD_STYLE[m]
        ax_h.plot(x_pos, rates, color=st["color"], lw=st["lw"], ls="-", marker=st["marker"],
                  ms=5.2, mec="white", mew=0.45, zorder=st["zorder"])
        if m == "SynBO":
            for xp, yv in zip(x_pos, rates):
                ax_h.annotate(f"{yv:.1f}%", (xp, yv), textcoords="offset points", xytext=(0, 6),
                              ha="center", fontsize=7.0, fontweight="bold", color=C_SYNBO_DARK)
    ax_h.set_xticks(x_pos)
    ax_h.set_xticklabels(["q = 1", "q = 2", "q = 5"])
    ax_h.set_xlim(-0.25, 2.25)
    ax_h.set_ylim(30, 108)
    ax_h.set_yticks([40, 60, 80, 100])
    ax_h.set_ylabel("Macro attainment (%)")
    ax_h.set_title("Within-budget attainment", loc="left", fontweight="bold", pad=5)
    ax_h.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
    add_panel_label(ax_h, "h")

    for ax in axes[1, :]:
        ax.set_xlabel("Batch size (q)")

    handles = [
        Line2D([0], [0], color=METHOD_STYLE[m]["color"], lw=METHOD_STYLE[m]["lw"], ls="-",
               marker=METHOD_STYLE[m]["marker"], ms=5.0, mec="white", mew=0.4, label=METHOD_STYLE[m]["label"])
        for m in methods
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=4, frameon=False, columnspacing=2.0, handlelength=2.2)
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0], h_pad=1.35, w_pad=1.35)

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"batch_size_sensitivity.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'batch_size_sensitivity'}.{{png,pdf}}")


if __name__ == "__main__":
    main()
