"""Plot locked-protocol surrogate mechanism diagnostics:
  1. surrogate_learning_crossover.{png,svg}     -- 4-dataset macro Top-5% recall (n=2..500)
  2. surrogate_shared_factor_transfer.{png,svg} -- n=20 kernel similarity vs. shared factors (2x2)
  3. surrogate_suzuki_crossover.{png,svg}       -- Suzuki locked-protocol crossover (Spearman & locality)

Run:
    source .venv/bin/activate
    python benchmark/ablation/plot_surrogate_transfer.py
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
PROBE_DIR = BASE / "results/surrogate_probe"
OUT_DIR = BASE / "figures"

# Reference Red-Blue-Purple palette
BLUE_DARK = "#2B7EB8"
BLUE_MED = "#7FB7DA"
BLUE_LIGHT = "#CFE3F1"
PURPLE_DARK = "#5E4FA2"
PURPLE_LIGHT = "#B8A9D9"
RED_DARK = "#C93B4E"
RED_LIGHT = "#E69AA4"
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
        "ytick.labelsize": 7.3,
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


def format_log_x(ax) -> None:
    ax.set_xscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 500]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1.85, 560)


def plot_learning_crossover(df: pd.DataFrame) -> None:
    # 4-dataset equal macro mean across BH1, Suzuki, CHA, Ir-Br
    ds_mean = df.groupby(["case", "n", "model"])[["top5_recall", "spearman"]].mean().reset_index()
    macro = ds_mean.groupby(["n", "model"])[["top5_recall", "spearman"]].mean().reset_index()

    fig, ax = plt.subplots(figsize=(4.45, 3.25))
    fig.subplots_adjust(left=0.145, right=0.96, top=0.83, bottom=0.16)

    # Subtle BO sparse-budget region shading (n <= 50)
    ax.axvspan(1.85, 50, color=BLUE_LIGHT, alpha=0.22, zorder=0)
    ax.axvline(20, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

    styles = [
        ("std",   "SynBO (std)", RED_DARK,  "--", 1.6, "s", 4.2, 4),
        ("hcgp1", "HCGP-1",      BLUE_MED,  "-",  1.5, "^", 4.2, 3),
        ("hcgp2", "SynBO",       BLUE_DARK, "-",  2.1, "o", 4.6, 5),
    ]
    curves = {}
    for key, label, col, ls, lw, mk, ms, zo in styles:
        sub = macro[macro["model"] == key].sort_values("n")
        ns = sub["n"].to_numpy(float)
        vals = 100.0 * sub["top5_recall"].to_numpy(float)
        curves[key] = dict(zip(ns.astype(int), vals))
        ax.plot(
            ns, vals, color=col, linestyle=ls, linewidth=lw,
            marker=mk, markersize=ms, markeredgecolor="white", markeredgewidth=0.45,
            label=label, zorder=zo,
        )

    # Clean 1-decimal value labels at key checkpoints (n=20, 50, 500)
    for n_pt in (20, 50):
        v_syn = curves["hcgp2"][n_pt]
        v_std = curves["std"][n_pt]
        ax.text(n_pt, v_syn + 2.0, f"{v_syn:.1f}", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color=BLUE_DARK)
        ax.text(n_pt, v_std - 2.3, f"{v_std:.1f}", ha="center", va="top",
                fontsize=6.5, color=RED_DARK)

    ax.text(500, curves["std"][500] + 1.8, f"{curves['std'][500]:.1f}", ha="right", va="bottom",
            fontsize=6.5, color=RED_DARK)
    ax.text(500, curves["hcgp2"][500] - 2.2, f"{curves['hcgp2'][500]:.1f}", ha="right", va="top",
            fontsize=6.6, fontweight="bold", color=BLUE_DARK)
    ax.text(500, curves["hcgp1"][500] - 2.2, f"{curves['hcgp1'][500]:.1f}", ha="right", va="top",
            fontsize=6.5, color=BLUE_MED)

    format_log_x(ax)
    ax.set_ylim(5, 66)
    ax.set_yticks([10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Training observations", labelpad=3)
    ax.set_ylabel("Held-out top-5% recall (%)", labelpad=4)
    ax.set_title("Surrogate top-target recall", fontsize=8.8, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="upper left", handlelength=1.8, labelspacing=0.35, borderaxespad=0.3)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"surrogate_learning_crossover.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'surrogate_learning_crossover'}.{{png,svg}}")


class TriadHandler(HandlerBase):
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


def plot_shared_factor_transfer(df_s: pd.DataFrame) -> None:
    agg = df_s.groupby(["case", "shared_factors", "model"])["mean_pair_k"].mean().reset_index()

    panels = [
        ("BH1",    "B–H (BH1)",     PURPLE_DARK, PURPLE_LIGHT),
        ("Suzuki", "Suzuki",        BLUE_DARK,   BLUE_LIGHT),
        ("CHA",    "C–H arylation", RED_DARK,    RED_LIGHT),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(6.65, 2.55), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.76, bottom=0.19, wspace=0.18)

    for idx, (case, title, dark_col, light_col) in enumerate(panels):
        ax = axes[idx]
        sub = agg[agg["case"] == case]
        s_syn = sub[sub["model"] == "hcgp2"].sort_values("shared_factors")
        s_std = sub[sub["model"] == "std"].sort_values("shared_factors")
        xs = s_syn["shared_factors"].to_numpy(int)
        y_syn = s_syn["mean_pair_k"].to_numpy(float)
        y_std = s_std["mean_pair_k"].to_numpy(float)

        ax.fill_between(xs, y_std, y_syn, where=(y_syn >= y_std),
                        color=light_col, alpha=0.28, interpolate=True, zorder=1)
        ax.plot(xs, y_std, color=light_col, ls="--", lw=1.55, marker="s", ms=4.4,
                markeredgecolor="white", markeredgewidth=0.45, zorder=3)
        ax.plot(xs, y_syn, color=dark_col, ls="-", lw=2.0, marker="o", ms=4.8,
                markeredgecolor="white", markeredgewidth=0.45, zorder=4)

        for xi, vs, vt in zip(xs, y_syn, y_std):
            ax.text(xi, vs + 0.032, f"{vs:.2f}", ha="center", va="bottom",
                    fontsize=6.2, fontweight="bold", color=dark_col)
            if xi >= 1:
                ax.text(xi, vt - 0.038, f"{vt:.2f}", ha="center", va="top",
                        fontsize=6.1, color="#52606D")

        ax.set_title(title, fontsize=8.3, fontweight="bold", loc="center", pad=5)
        ax.set_xticks(xs)
        ax.set_xlim(xs[0] - 0.35, xs[-1] + 0.35)
        ax.set_ylim(0.10, 0.98)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("Shared factors", fontsize=7.9, labelpad=3)
        if idx == 0:
            ax.set_ylabel("Kernel similarity k (n = 20)", fontsize=7.9, labelpad=4)

    fig.legend(
        [(PURPLE_LIGHT, BLUE_LIGHT, RED_LIGHT), (PURPLE_DARK, BLUE_DARK, RED_DARK)],
        ["SynBO (std)", "SynBO"],
        handler_map={tuple: TriadHandler()},
        ncols=2, loc="upper center", bbox_to_anchor=(0.53, 0.975),
        columnspacing=2.0, handlelength=2.2, handletextpad=0.55, fontsize=7.5,
    )

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"surrogate_shared_factor_transfer.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'surrogate_shared_factor_transfer'}.{{png,svg}}")


def plot_suzuki_crossover(df: pd.DataFrame) -> None:
    sub = df[df["case"] == "Suzuki"].groupby(["n", "model"])[["spearman", "locality_r"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95))
    fig.subplots_adjust(left=0.095, right=0.98, top=0.77, bottom=0.175, wspace=0.28)

    styles = [
        ("std",   "SynBO (std)", RED_DARK,    "--", 1.55, "s", 4.0, 4),
        ("hcgp1", "HCGP-1",      BLUE_MED,    "-",  1.45, "^", 4.0, 2),
        ("hcgp2", "HCGP-2",      BLUE_DARK,   "-",  2.0,  "o", 4.4, 5),
        ("hcgp3", "HCGP-3",      PURPLE_DARK, "-",  1.55, "D", 3.8, 3),
    ]

    specs = [
        ("locality_r", "Response locality (Pearson r)", (0.06, 0.175), [0.08, 0.10, 0.12, 0.14, 0.16]),
        ("spearman",   "Held-out Spearman ρ",           (0.0, 0.96),   [0.0, 0.2, 0.4, 0.6, 0.8]),
    ]

    for ax, (col_name, ylabel, ylim, yticks) in zip(axes, specs):
        ax.axvspan(1.85, 50, color=BLUE_LIGHT, alpha=0.22, zorder=0)
        ax.axvline(20, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
        for key, label, col, ls, lw, mk, ms, zo in styles:
            s = sub[sub["model"] == key].sort_values("n")
            ax.plot(
                s["n"], s[col_name], color=col, linestyle=ls, linewidth=lw,
                marker=mk, markersize=ms, markeredgecolor="white", markeredgewidth=0.4,
                label=label, zorder=zo,
            )
        format_log_x(ax)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel("Training observations", labelpad=3)
        ax.set_ylabel(ylabel, labelpad=4)

    axes[0].set_title("Suzuki · Kernel locality", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    axes[1].set_title("Suzuki · Posterior ranking", fontsize=8.4, fontweight="bold", loc="left", pad=6)

    handles = [
        Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=4.5,
               markeredgecolor="white", markeredgewidth=0.4, label=lbl)
        for _, lbl, col, ls, lw, mk, _, _ in styles
    ]
    fig.legend(handles=handles, ncols=4, loc="upper center", bbox_to_anchor=(0.54, 0.965),
               columnspacing=1.2, handlelength=1.7, handletextpad=0.4, fontsize=7.2)

    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"surrogate_suzuki_crossover.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'surrogate_suzuki_crossover'}.{{png,svg}}")


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROBE_DIR / "learning_curves.csv")
    df_s = pd.read_csv(PROBE_DIR / "shared_factor_n20.csv")
    plot_learning_crossover(df)
    plot_shared_factor_transfer(df_s)
    plot_suzuki_crossover(df)


if __name__ == "__main__":
    main()
