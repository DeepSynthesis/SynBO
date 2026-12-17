"""Plot exact LP target separability (Order-1 vs Order-2) and XOR rectangle counts.

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_target_separability.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import pandas as pd


BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "results/ablations/08_target_separability.csv"
OUT_DIR = BASE / "figures"
OUT_STEM = "target_separability"

TASK_ORDER = ["BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
TASK_LABELS = {
    "BH1": "BH1",
    "BH2": "BH2",
    "BH3": "BH3",
    "BH4": "BH4",
    "BH5": "BH5",
    "Suzuki": "Suzuki",
    "CHA": "CHA",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye\nlasers",
}

BLUE_DARK = "#2B7EB8"
BLUE_LIGHT = "#CFE3F1"
RED_DARK = "#C93B4E"
RED_LIGHT = "#F4CDD2"
PURPLE_DARK = "#5E4FA2"
INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.1,
        "axes.linewidth": 0.75,
        "text.color": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def fmt_xor(n: int) -> str:
    return f"{n:,}" if n >= 1000 else str(n)


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CSV)
    piv = df.pivot(index="order", columns="task", values="separable")
    xor_map = df[df["order"] == 1].set_index("task")["xor_rectangles"].to_dict()

    fig, ax = plt.subplots(figsize=(5.75, 2.2))
    fig.subplots_adjust(left=0.175, right=0.985, top=0.71, bottom=0.19)

    n_cols = len(TASK_ORDER)
    for col_i, task in enumerate(TASK_ORDER):
        for row_i, order in enumerate([1, 2]):
            y = 1 - row_i
            passed = bool(piv.loc[order, task])
            ax.add_patch(FancyBboxPatch(
                (col_i - 0.43, y - 0.39), 0.86, 0.78,
                boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=BLUE_LIGHT if passed else RED_LIGHT,
                edgecolor="white", linewidth=1.2, zorder=2,
            ))
            ax.text(
                col_i, y, "Yes" if passed else "No",
                ha="center", va="center", fontsize=7.5,
                fontweight="bold" if passed else "normal",
                color=BLUE_DARK if passed else RED_DARK, zorder=3,
            )

        n_xor = int(xor_map[task])
        ax.text(
            col_i, -0.78, fmt_xor(n_xor),
            ha="center", va="center", fontsize=6.9,
            fontweight="bold" if n_xor > 0 else "normal",
            color=PURPLE_DARK if n_xor > 0 else "#94A3B8",
        )

    ax.text(-0.62, -0.78, "2×2 swaps", ha="right", va="center", fontsize=7.2, color="#475569", fontweight="bold")
    ax.axhline(-0.50, color="#E2E8F0", linewidth=0.75, zorder=1)

    ax.set_xlim(-0.55, n_cols - 0.45)
    ax.set_ylim(-1.05, 1.55)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=4)

    ax.set_yticks([1, 0])
    ax.set_yticklabels(["Order 1", "Order 2"])
    ax.tick_params(axis="y", length=0, pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)

    fig.text(0.03, 0.905, "Target separability",
             fontsize=8.8, fontweight="bold", ha="left", va="baseline")

    handles = [
        Patch(facecolor=BLUE_LIGHT, edgecolor="white", label="Separable"),
        Patch(facecolor=RED_LIGHT, edgecolor="white", label="Inseparable"),
    ]
    fig.legend(handles=handles, ncols=2, loc="upper right", bbox_to_anchor=(0.985, 0.965),
               columnspacing=1.1, handlelength=1.15, handletextpad=0.4)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / OUT_STEM}.{{png,svg}}")


if __name__ == "__main__":
    main()
