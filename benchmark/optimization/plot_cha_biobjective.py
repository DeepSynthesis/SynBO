"""Plot bi-objective C-H arylation benchmark (max yield, min cost; 100 paired seeds, q=2, budget=100).

Run from the repository root after activating .venv:
    source .venv/bin/activate
    python benchmark/optimization/plot_cha_biobjective.py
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
C_CRIMSON = "#D53E50"
C_CRIMSON_DK = "#961E31"
C_BLUE_BG = "#D6E8F5"
C_ORANGE = "#CB6013"
C_OLIVE = "#BFB435"
C_OFAT = "#B8BDC2"
C_GREEDY = "#8898A8"
C_RANDOM = "#4B4B4B"
C_DARK = "#1A1A1A"
C_GRID = "#ECEFF3"

METHOD_STYLE = {
    "SynBO": dict(color=C_SYNBO, lw=2.1, marker="o", ms=3.8, zorder=10, label="SynBO"),
    "SynBO (std)": dict(color=C_STD, lw=1.6, marker="s", ms=3.4, zorder=9, label="SynBO (std)"),
    "BODi": dict(color=C_BODI, lw=1.45, marker="^", ms=3.5, zorder=8, label="BODi"),
    "EDBO+": dict(color=C_CRIMSON, lw=1.40, marker="v", ms=3.5, zorder=6, label="EDBO+"),
    "Dragonfly": dict(color=C_ORANGE, lw=1.35, marker=">", ms=3.3, zorder=5, label="Dragonfly"),
    "Gryffin": dict(color=C_OLIVE, lw=1.30, marker="<", ms=3.3, zorder=4, label="Gryffin"),
    "OFAT": dict(color=C_OFAT, lw=1.25, marker="p", ms=3.3, zorder=3, label="OFAT"),
    "Greedy": dict(color=C_GREEDY, lw=1.25, marker="h", ms=3.3, zorder=2, label="Greedy"),
    "Random": dict(color=C_RANDOM, lw=1.25, marker="d", ms=3.2, zorder=1, label="Random"),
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


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0,
            fontweight="bold", color="#111111", va="bottom", ha="left")


def emp_cdf(costs: np.ndarray, hits: np.ndarray, xs: np.ndarray) -> np.ndarray:
    n = len(costs)
    return np.array([100.0 * np.sum(hits & (costs <= x)) / n for x in xs])


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    z = np.load(OPT_DIR / "inputs/cha_mo/inputs.npz")
    outcomes = z["outcomes"]
    yld, cost = outcomes[:, 0], outcomes[:, 1]

    is_pf = np.ones(len(yld), dtype=bool)
    for i in range(len(yld)):
        if np.any((yld >= yld[i]) & (cost <= cost[i]) & ((yld > yld[i]) | (cost < cost[i]))):
            is_pf[i] = False
    pf_idx = np.where(is_pf)[0]
    pf_order = pf_idx[np.argsort(cost[pf_idx])]
    tgt_mask = (yld >= 85.0) & (cost <= 0.06)

    df_ps = pd.read_csv(OPT_DIR / "results/cha_biobjective/per_seed.csv.gz")
    df_sum = pd.read_csv(OPT_DIR / "results/cha_biobjective/summary.csv")

    code_to_name = {
        "synbo": "SynBO", "std": "SynBO (std)", "bodi": "BODi", "edbo": "EDBO+",
        "dragonfly": "Dragonfly", "gryffin": "Gryffin", "ofat": "OFAT",
        "greedy": "Greedy", "random": "Random",
    }
    order = ["SynBO", "SynBO (std)", "BODi", "EDBO+", "Dragonfly", "Gryffin", "OFAT", "Greedy", "Random"]

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    ax_a.scatter(cost[~tgt_mask & ~is_pf], yld[~tgt_mask & ~is_pf], s=8, color="#CBD5E1",
                 alpha=0.55, edgecolors="none", label="Feasible library (N = 1,728)", zorder=1)
    ax_a.axvspan(0.0, 0.06, ymin=0.85 / 1.05, ymax=1.0, color=C_BLUE_BG, alpha=0.55, zorder=0)
    ax_a.plot([0.06, 0.06], [85, 105], color=C_SYNBO, lw=0.8, alpha=0.6, zorder=2)
    ax_a.plot([0.0, 0.06], [85, 85], color=C_SYNBO, lw=0.8, alpha=0.6, zorder=2)
    ax_a.scatter(cost[tgt_mask], yld[tgt_mask], s=26, color=C_SYNBO, edgecolors="white",
                 linewidths=0.45, label="Primary target: yield ≥ 85%, cost ≤ 0.06 (9)", zorder=4)
    ax_a.plot(cost[pf_order], yld[pf_order], color=C_CRIMSON, lw=1.6, marker="o", ms=4.5,
              mfc=C_CRIMSON, mec="white", mew=0.45, label="Pareto front (9)", zorder=5)
    ax_a.set_xlim(0.0, 0.50)
    ax_a.set_ylim(-2, 105)
    ax_a.set_xlabel("Reaction cost (lower is better)")
    ax_a.set_ylabel("Reaction yield (%)")
    ax_a.set_title("CHA yield–cost landscape", loc="left", fontweight="bold", pad=6)
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.0, handletextpad=0.5)
    add_panel_label(ax_a, "a")

    xs = np.arange(0, 101, 2)
    mark_idx = [10, 20, 30, 40, 48]

    for m_name in order:
        m_code = [k for k, v in code_to_name.items() if v == m_name][0]
        sub = df_ps[df_ps["method"] == m_code]
        ys = emp_cdf(sub["y85_c006_cost"].to_numpy(), sub["y85_c006_hit"].astype(bool).to_numpy(), xs)
        st = METHOD_STYLE[m_name]
        ax_b.plot(xs, ys, color=st["color"], lw=st["lw"], ls="-", marker=st["marker"],
                  ms=st["ms"], markevery=mark_idx, mec="white", mew=0.35, zorder=st["zorder"], label=st["label"])
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-2, 104)
    ax_b.set_xlabel("Completed experiments")
    ax_b.set_ylabel("Target attainment (%)")
    ax_b.set_title("Primary target (yield ≥ 85%, cost ≤ 0.06)", loc="left", fontweight="bold", pad=6)
    ax_b.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
    add_panel_label(ax_b, "b")

    for m_name in order:
        m_code = [k for k, v in code_to_name.items() if v == m_name][0]
        sub = df_ps[df_ps["method"] == m_code]
        ys = emp_cdf(sub["hv_99_cost"].to_numpy(), sub["hv_99_hit"].astype(bool).to_numpy(), xs)
        st = METHOD_STYLE[m_name]
        ax_c.plot(xs, ys, color=st["color"], lw=st["lw"], ls="-", marker=st["marker"],
                  ms=st["ms"], markevery=mark_idx, mec="white", mew=0.35, zorder=st["zorder"], label=st["label"])
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-2, 104)
    ax_c.set_xlabel("Completed experiments")
    ax_c.set_ylabel("Attainment of 99% Pareto HV (%)")
    ax_c.set_title("Pareto hypervolume recovery (HV ≥ 99%)", loc="left", fontweight="bold", pad=6)
    ax_c.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
    add_panel_label(ax_c, "c")

    s_prim = df_sum[df_sum["target"] == "y85_c006"].set_index("method")
    s_hv99 = df_sum[df_sum["target"] == "hv_99"].set_index("method")
    bar_order = ["SynBO", "BODi", "Dragonfly", "Greedy", "SynBO-std", "OFAT", "EDBO+", "Random", "Gryffin"]
    bar_labels = [m.replace("SynBO-std", "SynBO (std)") for m in bar_order]
    y_pos = np.arange(len(bar_order))
    h = 0.36
    v1 = [s_prim.loc[m, "mean_experiments"] for m in bar_order]
    h1 = [int(s_prim.loc[m, "hits"]) for m in bar_order]
    v2 = [s_hv99.loc[m, "mean_experiments"] for m in bar_order]
    h2 = [int(s_hv99.loc[m, "hits"]) for m in bar_order]

    ax_d.barh(y_pos - h / 2, v1, height=h, color=C_SYNBO, label="Yield ≥ 85% & cost ≤ 0.06")
    ax_d.barh(y_pos + h / 2, v2, height=h, color=C_CRIMSON, label="HV ≥ 99% full Pareto HV")
    for i, (a, ha, b, hb) in enumerate(zip(v1, h1, v2, h2)):
        ax_d.text(a + 1.4, i - h / 2, f"{a:.1f} ({ha}%)", va="center", ha="left", fontsize=6.6, color=C_SYNBO_DARK)
        ax_d.text(b + 1.4, i + h / 2, f"{b:.1f} ({hb}%)", va="center", ha="left", fontsize=6.6, color=C_CRIMSON_DK)
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(bar_labels)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 128)
    ax_d.set_xlabel("Mean capped experiments (budget = 100)")
    ax_d.set_title("Mean experiments & attainment rate", loc="left", fontweight="bold", pad=6)
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.0)
    ax_d.grid(axis="x", color=C_GRID, lw=0.6, zorder=0)
    add_panel_label(ax_d, "d", x=-0.16, y=1.04)

    handles_bc = [
        Line2D([0], [0], color=METHOD_STYLE[m]["color"], lw=METHOD_STYLE[m]["lw"], ls="-",
               marker=METHOD_STYLE[m]["marker"], ms=METHOD_STYLE[m]["ms"] + 0.4,
               mec="white", mew=0.35, label=METHOD_STYLE[m]["label"])
        for m in order
    ]
    fig.legend(handles=handles_bc, loc="lower center", bbox_to_anchor=(0.5, -0.025),
               ncol=5, frameon=False, columnspacing=1.5, handlelength=2.1, fontsize=7.3)
    fig.tight_layout(rect=[0.0, 0.055, 1.0, 1.0], h_pad=1.6, w_pad=1.6)

    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"cha_biobjective.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'cha_biobjective'}.{{png,pdf}}")


if __name__ == "__main__":
    main()
