"""Plot six-benchmark retrospective attainment curves and capped mean experiment counts (q=2, budget=100).

Run from the repository root after activating .venv:
    source .venv/bin/activate
    python benchmark/optimization/plot_six_benchmarks.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR / "utils"))
from significance import signed_rank_exact, stars

LOCKED_CAMPAIGNS = OPT_DIR / "results/main/campaigns.csv.gz"
OUT_DIR = OPT_DIR / "figures"

METHOD_COLORS = {
    "SynBO": "#176BA0",
    "BODi": "#CA602B",
    "TabPFN v2-BO": "#35445D",
    "EDBO+": "#BE526E",
    "Dragonfly": "#168578",
    "Gryffin": "#B7842E",
    "OFAT": "#8065A1",
    "Greedy": "#856443",
    "Random": "#80868A",
}

METHOD_MARKERS = {
    "SynBO": "o", "BODi": "v", "TabPFN v2-BO": "D", "EDBO+": "^", "Dragonfly": "P",
    "Gryffin": ">", "OFAT": "X", "Greedy": "<", "Random": "h",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8.0,
            "axes.labelsize": 8.3,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "text.color": "#1A1A1A",
            "axes.labelcolor": "#1A1A1A",
            "xtick.color": "#262626",
            "ytick.color": "#262626",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax: plt.Axes, letter: str, x: float = -0.15, y: float = 1.06) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes, fontsize=11.0,
        fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def experiment_counts(campaigns: pd.DataFrame) -> pd.DataFrame:
    """Compute exact capped mean experiment counts and raw paired Wilcoxon-Pratt p-values vs SynBO."""
    records = []
    for dataset, runs in campaigns.groupby("dataset", sort=False):
        tasks = sorted(runs["task"].unique())
        assert runs["cost"].between(2, 100).all() and (runs["cost"] % 2 == 0).all()
        assert runs["success"].dtype == bool and runs.loc[~runs["success"], "cost"].eq(100).all()
        costs = runs.pivot(index=["task", "seed"], columns="method", values="cost")
        assert costs.notna().all().all()
        totals = costs.groupby(level="seed").sum()
        hits = runs.groupby("method")["success"].sum()
        comparators = totals.columns.drop("SynBO")
        raw = pd.Series({m: signed_rank_exact(totals[m] - totals["SynBO"])["p_raw"] for m in comparators})
        label = dataset.replace("B-H", "B–H").replace("Ir-Br", "Ir–Br").replace("dye_lasers", "Dye lasers")
        for method in totals:
            p = raw.get(method, np.nan)
            records.append(dict(
                dataset=label,
                method=method,
                seeds=len(totals),
                mean_experiments=totals[method].mean() / len(tasks),
                mean_extra_vs_synbo=(totals[method] - totals["SynBO"]).mean() / len(tasks),
                hits=int(hits[method]),
                trajectories=len(costs),
                p_raw=p,
                stars=stars(p) if pd.notna(p) else "",
            ))
    return pd.DataFrame(records)


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    methods = list(METHOD_COLORS)
    raw_df = pd.read_csv(LOCKED_CAMPAIGNS)
    campaigns = (
        raw_df[(raw_df["representation"] != "onehot") & (raw_df["method"].isin(methods))]
        .rename(columns={"capped_experiments": "cost", "hit": "success"})
        [["dataset", "task", "method", "seed", "cost", "success"]]
        .copy()
    )
    campaigns["success"] = campaigns["success"].astype(bool)
    campaigns["cost"] = campaigns["cost"].astype(int)

    summary = experiment_counts(campaigns)

    budgets = np.arange(0, 101, 2)
    smooth_x = np.linspace(0, 100, 501)
    panels = [
        ("B-H", "B–H", "B–H coupling"),
        ("Suzuki", "Suzuki", "Suzuki coupling"),
        ("CHA", "CHA", "C–H arylation"),
        ("Ir-Br", "Ir–Br", "Ir–Br dehalogenation"),
        ("TrpB", "TrpB", "TrpB fitness"),
        ("dye_lasers", "Dye lasers", "Dye lasers"),
    ]
    fig = plt.figure(figsize=(7.2, 6.05))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.79], left=0.095, right=0.978,
                          top=0.845, bottom=0.062, wspace=0.30, hspace=0.65)
    for i, (dataset, label, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        subset = campaigns[campaigns["dataset"] == dataset]
        for method in methods:
            rows = subset[subset["method"] == method]
            if rows.empty:
                continue
            hit_costs = np.sort(rows.loc[rows["success"], "cost"])
            rate = 100.0 * np.searchsorted(hit_costs, budgets, side="right") / len(rows)
            smooth_rate = PchipInterpolator(budgets, rate)(smooth_x)
            marker_batches = np.arange(4 + methods.index(method), len(budgets), 18)
            ax.plot(smooth_x, smooth_rate, color=METHOD_COLORS[method], linestyle="solid",
                    linewidth=1.8 if method == "SynBO" else 1.05, solid_capstyle="round",
                    marker=METHOD_MARKERS[method], markevery=np.searchsorted(smooth_x, budgets[marker_batches]),
                    markersize=3.4, markeredgecolor="white", markeredgewidth=0.35,
                    zorder=4 if method == "SynBO" else 2)

        synbo = summary.query("dataset == @label and method == 'SynBO'").iloc[0]
        hit_pct = 100.0 * synbo.hits / synbo.trajectories
        ax.text(0, 1.16, title, transform=ax.transAxes, ha="left", va="baseline", fontsize=8.4, weight="bold")
        ax.text(0, 1.035, f"SynBO  {synbo.mean_experiments:.1f} exp. · {hit_pct:g}% hit",
                transform=ax.transAxes, ha="left", va="baseline", fontsize=7, color="#445361")
        panel_label(ax, "abcdef"[i], x=-0.17, y=1.14)
        ax.set(xlim=(0, 100), ylim=(-2, 103), xticks=[0, 20, 40, 60, 80, 100], yticks=[0, 25, 50, 75, 100])
        ax.spines["left"].set_bounds(0, 100)
        ax.tick_params(labelsize=7, pad=2)
        if i % 3 == 0:
            ax.set_ylabel("Target attainment (%)", fontsize=7.6, labelpad=3)
        if i >= 3:
            ax.set_xlabel("Completed experiments", fontsize=7.6, labelpad=2)

    datasets = [label for _, label, _ in panels]
    ax_g = fig.add_subplot(gs[2, :])
    box = ax_g.get_position()
    ax_g.set_position([box.x0, box.y0 - 0.017, box.width, box.height])
    means = summary.pivot(index="dataset", columns="method", values="mean_experiments").reindex(index=datasets, columns=methods)
    symbols = summary.pivot(index="dataset", columns="method", values="stars").reindex(index=datasets, columns=methods)
    cmap = LinearSegmentedColormap.from_list("experiment_counts", ["#165780", "#5994B5", "#BBD7E6", "#F4F8FA"])
    cmap.set_bad("#F2F2F2")
    ax_g.pcolormesh(np.arange(len(methods) + 1) - 0.5, np.arange(len(datasets) + 1) - 0.5, means,
                    cmap=cmap, vmin=20, vmax=100, edgecolors="white", linewidth=0.55)
    ax_g.invert_yaxis()
    for row, dataset in enumerate(datasets):
        for col, method in enumerate(methods):
            value = means.loc[dataset, method]
            mark = symbols.loc[dataset, method]
            label = "—" if pd.isna(value) else f"{value:.2f}"
            if pd.notna(mark) and mark:
                label += r"$^{\mathrm{" + mark + "}}$"
            ax_g.text(col, row, label, ha="center", va="center", fontsize=7.4,
                      fontweight="bold" if method == "SynBO" else "normal",
                      color="white" if (pd.notna(value) and value < 37) else "black")
    method_labels = [m.replace(" v2-BO", "\nv2-BO") for m in methods]
    ax_g.set_xticks(range(len(methods)), method_labels)
    ax_g.set_yticks(range(len(datasets)), datasets)
    ax_g.tick_params(top=False, bottom=False, left=False, labeltop=True, labelbottom=False, pad=2, labelsize=7.4)
    ax_g.spines[:].set_visible(False)
    panel_label(ax_g, "g", x=-0.048, y=1.34)
    ax_g.text(0, 1.36, "Mean experiments to target", transform=ax_g.transAxes, fontsize=8.4,
              fontweight="bold", va="baseline")
    ax_g.text(0, -0.105, "Two-sided paired Wilcoxon–Pratt p vs SynBO    * < 0.05    ** < 0.01    *** < 0.001    ns ≥ 0.05",
              transform=ax_g.transAxes, ha="left", va="top", fontsize=7.0)

    top_row = methods[:5]
    bot_row = methods[5:]
    legend_order = []
    for col_i in range(5):
        legend_order.append(top_row[col_i])
        if col_i < len(bot_row):
            legend_order.append(bot_row[col_i])
    handles = [Line2D([], [], label=m, color=METHOD_COLORS[m], linestyle="solid",
                      linewidth=1.8 if m == "SynBO" else 1.05, marker=METHOD_MARKERS[m],
                      markersize=4, markeredgewidth=0.35, markeredgecolor="white") for m in legend_order]
    fig.legend(handles=handles, ncols=5, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               columnspacing=2.0, handlelength=2.1, handletextpad=0.55, labelspacing=0.55, fontsize=7.9)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"six_benchmarks_attainment.{ext}", dpi=350, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'six_benchmarks_attainment'}.{{pdf,png}}")


if __name__ == "__main__":
    main()
