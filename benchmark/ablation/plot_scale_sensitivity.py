"""Plot prior lengthscale sensitivity (0.5x to 2.0x d_rms) across 6 datasets.

Outputs both a compact macro-mean summary panel (scale_sensitivity_summary)
and a full 6-dataset 2x3 grid (scale_sensitivity_grid) in the red-blue-purple palette.

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_scale_sensitivity.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "results/ablations/03_scale_sensitivity.csv"
OUT_DIR = BASE / "figures"

DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
DATASET_LABELS = {
    "B-H": "B–H",
    "Suzuki": "Suzuki",
    "CHA": "C–H arylation",
    "Ir-Br": "Ir–Br",
    "TrpB": "TrpB",
    "dye_lasers": "Dye lasers",
}

# Column-matched Purple / Blue / Crimson-Red triad (dark = SynBO, light = SynBO-std)
PURPLE_DARK, PURPLE_LIGHT = "#5E4FA2", "#B8A9D9"
BLUE_DARK, BLUE_LIGHT = "#2B7EB8", "#94C2E0"
RED_DARK, RED_LIGHT = "#C93B4E", "#E69AA4"
PANEL_COLORS = [
    (PURPLE_DARK, PURPLE_LIGHT), (BLUE_DARK, BLUE_LIGHT), (RED_DARK, RED_LIGHT),
    (PURPLE_DARK, PURPLE_LIGHT), (BLUE_DARK, BLUE_LIGHT), (RED_DARK, RED_LIGHT),
]

INK = "#1A1A1A"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.labelsize": 8.2,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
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


def plot_summary(df: pd.DataFrame) -> None:
    scales = np.array([0.5, 0.707, 1.0, 1.5, 2.0])
    x_pos = np.log2(scales)
    x_labels = ["0.5×", "0.71×", "1.0×", "1.5×", "2.0×"]

    macro = df.groupby("scale")[["synbo", "std"]].mean().loc[scales]
    syn = macro["synbo"].to_numpy(dtype=float)
    std = macro["std"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(3.7, 3.15))
    fig.subplots_adjust(left=0.17, right=0.955, top=0.84, bottom=0.165)

    ax.axvline(0.0, color="#CBD5E1", linestyle=":", linewidth=0.95, zorder=1)
    ax.fill_between(x_pos, syn, std, where=(std >= syn),
                    color=BLUE_DARK, alpha=0.09, interpolate=True, zorder=2)

    ax.plot(
        x_pos, std,
        color="#78BBE4", linestyle="--", linewidth=1.45,
        marker="s", markersize=4.8, markeredgecolor="white", markeredgewidth=0.5,
        label="SynBO (std)", zorder=4,
    )
    ax.plot(
        x_pos, syn,
        color=BLUE_DARK, linestyle="-", linewidth=2.0,
        marker="o", markersize=5.2, markeredgecolor="white", markeredgewidth=0.5,
        label="SynBO", zorder=5,
    )

    for idx_s, (xi, y_syn, y_std) in enumerate(zip(x_pos, syn, std)):
        dx_std = 0.14 if idx_s == 1 else 0.0
        ax.text(xi + dx_std, y_std + 1.35, f"{y_std:.1f}", ha="center", va="bottom",
                fontsize=6.6, color="#4D8EC0")
        ax.text(xi, y_syn - 1.55, f"{y_syn:.1f}", ha="center", va="top",
                fontsize=6.7, fontweight="bold", color=BLUE_DARK)

    ax.set_title("Lengthscale prior sensitivity", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(x_pos[0] - 0.24, x_pos[-1] + 0.24)
    ax.set_ylim(22, 54)
    ax.set_yticks([25, 35, 45])
    ax.set_xlabel(r"Prior scale ($\times\,d_{\mathrm{rms}}$)", labelpad=3)
    ax.set_ylabel("Mean experiments", labelpad=4)
    ax.legend(loc="upper right", handlelength=1.9, labelspacing=0.4, borderaxespad=0.2)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"scale_sensitivity_summary.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'scale_sensitivity_summary'}.{{png,svg}}")


class TriadHandler(HandlerBase):
    """Draw three side-by-side color swatches matching the reference triad legend."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        colors = orig_handle
        gap = 1.6
        sw = (width - 2 * gap) / 3.0
        sh = height * 0.88
        y0 = ydescent + (height - sh) * 0.5
        return [
            Rectangle((xdescent + i * (sw + gap), y0), sw, sh,
                      facecolor=c, edgecolor="none", transform=trans)
            for i, c in enumerate(colors)
        ]


def plot_grid(df: pd.DataFrame) -> None:
    scales = np.array([0.5, 0.707, 1.0, 1.5, 2.0])
    x_pos = np.log2(scales)
    x_labels = ["0.5", "0.71", "1.0", "1.5", "2.0"]

    fig, axes = plt.subplots(2, 3, figsize=(6.65, 3.95))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.83, bottom=0.135, hspace=0.42, wspace=0.25)

    for idx, ds in enumerate(DATASET_ORDER):
        ax = axes[idx // 3, idx % 3]
        dark_col, light_col = PANEL_COLORS[idx]
        sub = df[df["dataset"] == ds].set_index("scale").loc[scales]
        syn = sub["synbo"].to_numpy(dtype=float)
        std = sub["std"].to_numpy(dtype=float)

        ax.axvline(0.0, color="#CBD5E1", linestyle=":", linewidth=0.8, zorder=1)
        ax.fill_between(x_pos, syn, std, where=(std >= syn),
                        color=light_col, alpha=0.22, interpolate=True, zorder=2)
        ax.plot(
            x_pos, std,
            color=light_col, linestyle="--", linewidth=1.45,
            marker="s", markersize=4.0, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )
        ax.plot(
            x_pos, syn,
            color=dark_col, linestyle="-", linewidth=1.95,
            marker="o", markersize=4.4, markeredgecolor="white", markeredgewidth=0.45, zorder=5,
        )

        ymin = max(12.0, np.floor((min(syn.min(), std.min()) - 4.0) / 5.0) * 5.0)
        ymax = np.ceil((max(syn.max(), std.max()) + 6.0) / 5.0) * 5.0
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(x_pos[0] - 0.18, x_pos[-1] + 0.18)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=7.0)
        ax.tick_params(axis="y", labelsize=7.1)
        ax.set_title(DATASET_LABELS[ds], fontsize=8.3, fontweight="bold", loc="center", pad=5)

        if idx % 3 == 0:
            ax.set_ylabel("Mean experiments", fontsize=8.0, labelpad=3)
        if idx >= 3:
            ax.set_xlabel(r"Prior scale ($\times\,d_{\mathrm{rms}}$)", fontsize=7.8, labelpad=3)

    # Reference-style triad swatch legend at top
    triad_syn = (PURPLE_DARK, BLUE_DARK, RED_DARK)
    triad_std = (PURPLE_LIGHT, BLUE_LIGHT, RED_LIGHT)
    fig.legend(
        [triad_std, triad_syn],
        ["SynBO (std)", "SynBO"],
        handler_map={tuple: TriadHandler()},
        ncols=2, loc="upper center", bbox_to_anchor=(0.53, 0.965),
        columnspacing=2.0, handlelength=2.2, handletextpad=0.55, fontsize=7.6,
    )

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"scale_sensitivity_grid.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'scale_sensitivity_grid'}.{{png,svg}}")


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    plot_summary(df)
    plot_grid(df)


if __name__ == "__main__":
    main()
