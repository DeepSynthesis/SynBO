"""Summarize locked Protocol A CHA bi-objective (max yield, min cost) results and plot figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.multi_objective.pareto import is_non_dominated
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO = EXP_DIR.parents[1]
sys.path.insert(0, str(EXP_DIR / "utils"))
from significance import signed_rank_exact, stars

OUT_ROOT = EXP_DIR / "results/cha_biobjective"
RUNS_DIR = OUT_ROOT / "runs"
INPUTS_DIR = EXP_DIR / "inputs/cha_mo"
TABLES_DIR = OUT_ROOT
FIGS_DIR = OUT_ROOT / "figures"

MAIN_METHODS = [
    ("synbo", "SynBO"),
    ("std", "SynBO (std)"),
    ("bodi", "BODi"),
    ("edbo", "EDBO+"),
    ("dragonfly", "Dragonfly"),
    ("ofat", "OFAT"),
    ("greedy", "Greedy"),
    ("gryffin", "Gryffin"),
    ("random", "Random"),
]

ABLATION_METHODS = [
    ("synbo", "SynBO (DFT+proc)"),
    ("std", "SynBO-std (DFT+proc)"),
    ("synbo_oh", "SynBO (one-hot)"),
    ("std_oh", "SynBO-std (one-hot)"),
]

# Harmonized palette matching main & supplementary figures
C_SYNBO = "#2B7EB8"
C_SYNBO_DARK = "#174B73"
C_CRIMSON = "#D53E50"
C_CRIMSON_DARK = "#961E31"
C_BLUE_BG = "#D6E8F5"
C_GRID = "#ECEFF3"
C_DARK = "#1A1A1A"

METHOD_STYLE = {
    "synbo":     dict(label="SynBO",       color=C_SYNBO,   lw=2.05, marker="o", ms=3.8, zorder=10),
    "std":       dict(label="SynBO (std)", color="#78BBE4", lw=1.50, marker="s", ms=3.4, zorder=9),
    "bodi":      dict(label="BODi",        color="#389B70", lw=1.35, marker="v", ms=3.5, zorder=8),
    "edbo":      dict(label="EDBO+",       color=C_CRIMSON, lw=1.35, marker="^", ms=3.5, zorder=7),
    "dragonfly": dict(label="Dragonfly",   color="#CB6013", lw=1.30, marker="P", ms=3.5, zorder=6),
    "ofat":      dict(label="OFAT",        color="#B8BDC2", lw=1.15, marker="X", ms=3.4, zorder=5),
    "greedy":    dict(label="Greedy",      color="#8898A8", lw=1.15, marker="<", ms=3.4, zorder=4),
    "gryffin":   dict(label="Gryffin",     color="#BFB435", lw=1.15, marker=">", ms=3.4, zorder=3),
    "random":    dict(label="Random",      color="#4B4B4B", lw=1.10, marker="h", ms=3.3, zorder=2),
}


def compute_hv_trajectory(yn: np.ndarray, cn: np.ndarray, rows: list[int], budget: int = 100, q: int = 2) -> np.ndarray:
    """Compute normalized hypervolume at each batch end (2, 4, ..., 100)."""
    hv_calc = Hypervolume(ref_point=torch.zeros(2, dtype=torch.double))
    pts = np.column_stack([yn[rows], cn[rows]])
    curve = []
    for end in range(q, budget + 1, q):
        y_t = torch.as_tensor(pts[:end], dtype=torch.double)
        nd = is_non_dominated(y_t)
        curve.append(float(hv_calc.compute(y_t[nd])))
    return np.asarray(curve, dtype=np.float64)


def first_hit_mask(rows: list[int], mask: np.ndarray, budget: int = 100, q: int = 2) -> tuple[int, bool]:
    hits = np.flatnonzero(mask[rows[:budget]])
    if hits.size == 0:
        return budget, False
    pos = int(hits[0]) + 1
    batch_end = ((pos - 1) // q + 1) * q
    return min(batch_end, budget), batch_end <= budget


def first_hit_hv(hv_curve: np.ndarray, target_hv: float, budget: int = 100, q: int = 2) -> tuple[int, bool]:
    hits = np.flatnonzero(hv_curve >= target_hv)
    if hits.size == 0:
        return budget, False
    batch_end = (int(hits[0]) + 1) * q
    return min(batch_end, budget), batch_end <= budget


def _configure_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "text.color": C_DARK,
        "axes.labelcolor": C_DARK,
        "xtick.color": "#262626",
        "ytick.color": "#262626",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def plot_cha_biobjective(
    y_all: np.ndarray,
    c_all: np.ndarray,
    prim_mask: np.ndarray,
    pareto_mask: np.ndarray,
    df_seed: pd.DataFrame,
    df_sum: pd.DataFrame,
    mean_hv_df: pd.DataFrame,
) -> None:
    """Plot 4-panel CHA bi-objective benchmark figure."""
    _configure_plot_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    budgets = np.arange(0, 101, 2)
    smooth_x = np.linspace(0, 100, 501)

    # Panel a: CHA (yield, cost) landscape + Pareto front + target region
    other_mask = ~prim_mask & ~pareto_mask
    ax_a.scatter(
        c_all[other_mask], y_all[other_mask], s=8, color="#CBD5E1",
        alpha=0.55, edgecolors="none", zorder=1,
    )
    ax_a.add_patch(
        Rectangle((0.0, 85.0), 0.06, 15.0, facecolor=C_BLUE_BG, alpha=0.55, edgecolor="none", zorder=0)
    )
    ax_a.plot([0.06, 0.06], [85.0, 100.0], color=C_SYNBO, lw=0.85, alpha=0.65, zorder=2)
    ax_a.plot([0.0, 0.06], [85.0, 85.0], color=C_SYNBO, lw=0.85, alpha=0.65, zorder=2)
    ax_a.scatter(
        c_all[prim_mask], y_all[prim_mask], s=28, color=C_SYNBO,
        edgecolors="white", linewidths=0.45, zorder=4,
    )
    pf_idx = np.flatnonzero(pareto_mask)
    pf_ord = pf_idx[np.argsort(c_all[pf_idx])]
    ax_a.plot(
        c_all[pf_ord], y_all[pf_ord], color=C_CRIMSON, lw=1.6, marker="o",
        ms=4.6, mfc=C_CRIMSON, mec="white", mew=0.45, zorder=5,
    )
    ax_a.set_xlim(0.0, 0.50)
    ax_a.set_ylim(-2.0, 104.0)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.spines["left"].set_bounds(0, 100)
    ax_a.set_xlabel("Reaction cost", labelpad=4)
    ax_a.set_ylabel("Reaction yield (%)", labelpad=4)
    handles_a = [
        Line2D([0], [0], ls="none", marker="o", ms=4.2, mfc="#CBD5E1", mec="none", label="Candidates"),
        Line2D([0], [0], ls="none", marker="o", ms=5.0, mfc=C_SYNBO, mec="white", mew=0.45, label="Target"),
        Line2D([0], [0], ls="-", color=C_CRIMSON, lw=1.6, marker="o", ms=4.6, mfc=C_CRIMSON, mec="white", mew=0.45, label="Pareto front"),
    ]
    leg_a = ax_a.legend(
        handles=handles_a, loc="lower right", frameon=True,
        facecolor="white", framealpha=0.88, edgecolor="none",
        fontsize=7.4, handletextpad=0.5, borderpad=0.3,
    )
    leg_a.set_zorder(10)

    # Panel b: Target attainment curves (yield >= 85%, cost <= 0.06)
    available_keys = [k for k, _ in MAIN_METHODS if k in set(df_seed["method"])]
    for idx, key in enumerate(available_keys):
        st = METHOD_STYLE[key]
        sub = df_seed[df_seed["method"] == key]
        hit_costs = np.sort(sub.loc[sub["y85_c006_hit"].astype(bool), "y85_c006_cost"].to_numpy())
        rate = 100.0 * np.searchsorted(hit_costs, budgets, side="right") / len(sub)
        smooth_r = PchipInterpolator(budgets, rate)(smooth_x)
        mark_batches = np.arange(4 + idx, len(budgets), 14)
        mark_idx = np.searchsorted(smooth_x, budgets[mark_batches])
        ax_b.plot(
            smooth_x, smooth_r, color=st["color"], lw=st["lw"], ls="-",
            solid_capstyle="round", marker=st["marker"], markevery=mark_idx,
            ms=st["ms"], mec="white", mew=0.35, zorder=st["zorder"],
        )
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-2, 104)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.spines["left"].set_bounds(0, 100)
    ax_b.set_xlabel("Completed experiments", labelpad=4)
    ax_b.set_ylabel("Target attainment (%)", labelpad=4)
    ax_b.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    # Panel c: Mean normalized HV coverage curves
    b_hv = mean_hv_df["experiments"].to_numpy(dtype=float)
    for idx, key in enumerate(available_keys):
        if key not in mean_hv_df.columns:
            continue
        st = METHOD_STYLE[key]
        mean_hv = mean_hv_df[key].to_numpy(dtype=float)
        mark_idx = np.arange(idx + 3, len(b_hv), 9)
        ax_c.plot(
            b_hv, mean_hv, color=st["color"], lw=st["lw"], ls="-",
            solid_capstyle="round", marker=st["marker"], markevery=mark_idx,
            ms=st["ms"], mec="white", mew=0.35, zorder=st["zorder"],
        )
    ax_c.axhline(98.0, color="#94A3B8", ls="--", lw=0.8, zorder=1)
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(50, 101)
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    ax_c.set_yticks([50, 60, 70, 80, 90, 100])
    ax_c.spines["left"].set_bounds(50, 100)
    ax_c.set_xlabel("Completed experiments", labelpad=4)
    ax_c.set_ylabel("Hypervolume coverage (%)", labelpad=4)
    ax_c.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    # Panel d: Grouped bar chart of mean capped experiments (no significance stars)
    main_keys = [k for k, _ in MAIN_METHODS]
    s_prim = df_sum[(df_sum["target"] == "y85_c006") & (df_sum["method_key"].isin(main_keys))].copy()
    s_hv98 = df_sum[(df_sum["target"] == "hv_98") & (df_sum["method_key"].isin(main_keys))].copy()
    order_keys = s_prim.sort_values("mean_experiments")["method_key"].tolist()
    s_prim = s_prim.set_index("method_key").loc[order_keys]
    s_hv98 = s_hv98.set_index("method_key").loc[order_keys]
    y_pos = np.arange(len(order_keys))
    h_bar = 0.36
    b1 = ax_d.barh(
        y_pos - h_bar / 2, s_prim["mean_experiments"], h_bar,
        color=C_SYNBO, label="Yield ≥ 85%, cost ≤ 0.06", zorder=3,
    )
    b2 = ax_d.barh(
        y_pos + h_bar / 2, s_hv98["mean_experiments"], h_bar,
        color=C_CRIMSON, label="HV ≥ 98%", zorder=3,
    )
    for bar, (_, r) in zip(b1, s_prim.iterrows()):
        ax_d.text(
            bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
            f"{r['mean_experiments']:.1f}", va="center", ha="left",
            fontsize=7.0, color=C_SYNBO_DARK,
        )
    for bar, (_, r) in zip(b2, s_hv98.iterrows()):
        ax_d.text(
            bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
            f"{r['mean_experiments']:.1f}", va="center", ha="left",
            fontsize=7.0, color=C_CRIMSON_DARK,
        )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([METHOD_STYLE[k]["label"] for k in order_keys], fontsize=7.8)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 114)
    ax_d.set_xticks([0, 20, 40, 60, 80, 100])
    ax_d.spines["bottom"].set_bounds(0, 100)
    ax_d.set_xlabel("Mean experiments", labelpad=4)
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.3, handletextpad=0.5)
    ax_d.grid(axis="x", color=C_GRID, lw=0.6, zorder=0)

    # Single shared legend for panels b and c
    handles = [
        Line2D(
            [0], [0], color=METHOD_STYLE[k]["color"], lw=METHOD_STYLE[k]["lw"], ls="-",
            marker=METHOD_STYLE[k]["marker"], ms=METHOD_STYLE[k]["ms"] + 0.4,
            mec="white", mew=0.35, label=METHOD_STYLE[k]["label"],
        )
        for k in available_keys
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=5, frameon=False, columnspacing=1.6, handlelength=2.1,
        handletextpad=0.45, fontsize=7.5,
    )

    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.99], h_pad=1.6, w_pad=1.8)

    # Place panel letters cleanly aligned by column in figure coordinates
    left_col_x = min(ax_a.get_position().x0, ax_c.get_position().x0) - 0.052
    right_col_x = min(ax_b.get_position().x0, ax_d.get_position().x0) - 0.052
    for ax_p, letter, fx in (
        (ax_a, "a", left_col_x),
        (ax_b, "b", right_col_x),
        (ax_c, "c", left_col_x),
        (ax_d, "d", right_col_x),
    ):
        fy = ax_p.get_position().y1 + 0.014
        fig.text(fx, fy, letter, fontsize=11.0, fontweight="bold", color="#111111", va="bottom", ha="left")
    for ext in ("png", "pdf", "svg"):
        out_path = FIGS_DIR / f"cha_biobjective.{ext}"
        fig.savefig(out_path, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved {FIGS_DIR / 'cha_biobjective'}.{{png,pdf,svg}}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and plot CHA bi-objective results.")
    parser.add_argument("--plot-only", action="store_true", help="Replot figure directly from saved CSVs.")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((INPUTS_DIR / "design.json").read_text())
    with np.load(INPUTS_DIR / "inputs.npz", allow_pickle=False) as z:
        y_all = z["outcomes"][:, 0]
        c_all = z["outcomes"][:, 1]
        score_all = z["score"]
        codes = z["codes"]

    yn = (y_all - y_all.min()) / (y_all.max() - y_all.min())
    cn = (c_all.max() - c_all) / (c_all.max() - c_all.min())
    hv_calc = Hypervolume(ref_point=torch.zeros(2, dtype=torch.double))
    y_full = torch.as_tensor(np.column_stack([yn, cn]), dtype=torch.double)
    pareto_mask = is_non_dominated(y_full).numpy()
    hv_full = float(hv_calc.compute(y_full[pareto_mask]))
    prim_mask = (y_all >= 85.0) & (c_all <= 0.06)

    if args.plot_only or not RUNS_DIR.is_dir():
        df_seed = pd.read_csv(TABLES_DIR / "per_seed.csv.gz")
        df_sum = pd.read_csv(TABLES_DIR / "summary.csv")
        mean_hv_df = pd.read_csv(TABLES_DIR / "mean_hv_curves.csv")
        plot_cha_biobjective(y_all, c_all, prim_mask, pareto_mask, df_seed, df_sum, mean_hv_df)
        return

    # Define all bi-objective attainment targets
    point_targets = {
        "y85_c006": ("yield >= 85 & cost <= 0.06 (top 0.52%, 9 pts)", (y_all >= 85.0) & (c_all <= 0.06)),
        "y90_c010": ("yield >= 90 & cost <= 0.10 (top 0.46%, 8 pts)", (y_all >= 90.0) & (c_all <= 0.10)),
        "y80_c005": ("yield >= 80 & cost <= 0.05 (top 0.46%, 8 pts)", (y_all >= 80.0) & (c_all <= 0.05)),
        "scalar_top005": ("norm_yield * norm_low_cost top 0.5% (9 pts)", score_all >= float(np.quantile(score_all, 0.995))),
    }
    hv_targets = {
        "hv_95": ("HV >= 95% full Pareto HV", 0.95 * hv_full),
        "hv_98": ("HV >= 98% full Pareto HV", 0.98 * hv_full),
        "hv_99": ("HV >= 99% full Pareto HV", 0.99 * hv_full),
    }

    # Load all completed trajectories
    all_keys = [k for k, _ in MAIN_METHODS] + ["synbo_oh", "std_oh"]
    trajs: dict[str, dict[int, list[int]]] = {}
    hv_curves: dict[str, np.ndarray] = {}
    for key in all_keys:
        folder = RUNS_DIR / key
        if not folder.is_dir():
            continue
        seed_map = {}
        curves = []
        for s in range(1, 101):
            p = folder / f"{s:03d}.json"
            if not p.exists():
                continue
            rec = json.loads(p.read_text())
            rows = rec["rows"]
            assert len(rows) == 100 and len(set(rows)) == 100 and rows[:2] == meta["starts"][s - 1]
            seed_map[s] = rows
            curves.append(compute_hv_trajectory(yn, cn, rows))
        if len(seed_map) == 100:
            trajs[key] = seed_map
            hv_curves[key] = np.stack(curves, axis=0) / hv_full * 100.0  # shape (100, 50) in %

    print(f"Loaded complete 100-seed methods: {list(trajs.keys())}")
    print(f"Full CHA Pareto front: {int(pareto_mask.sum())} points, Full normalized HV = {hv_full:.6f}")

    # Score every method on every target
    per_seed_rows = []
    for key, seed_map in trajs.items():
        for s in range(1, 101):
            rows = seed_map[s]
            hv_c = hv_curves[key][s - 1] / 100.0 * hv_full
            rec = dict(method=key, seed=s, final_hv_pct=float(hv_curves[key][s - 1, -1]))
            for tkey, (_, mask) in point_targets.items():
                c, h = first_hit_mask(rows, mask)
                rec[f"{tkey}_cost"] = c
                rec[f"{tkey}_hit"] = h
            for hkey, (_, thr) in hv_targets.items():
                c, h = first_hit_hv(hv_c, thr)
                rec[f"{hkey}_cost"] = c
                rec[f"{hkey}_hit"] = h
            per_seed_rows.append(rec)
    df_seed = pd.DataFrame(per_seed_rows)
    df_seed.to_csv(TABLES_DIR / "cha_mo_per_seed.csv", index=False)

    # Compile main summary table across all targets (paired exact Wilcoxon-Pratt vs SynBO)
    target_order = ["y85_c006", "y90_c010", "y80_c005", "scalar_top005", "hv_95", "hv_98", "hv_99"]
    summary_rows = []
    syn_df = df_seed[df_seed["method"] == "synbo"].sort_values("seed")
    for tkey in target_order:
        desc = point_targets[tkey][0] if tkey in point_targets else hv_targets[tkey][0]
        syn_c = syn_df[f"{tkey}_cost"].to_numpy(dtype=float)
        print(f"\n=== TARGET: {tkey} ({desc}) ===")
        for key, label in MAIN_METHODS + [("synbo_oh", "SynBO (one-hot)"), ("std_oh", "SynBO-std (one-hot)")]:
            if key not in trajs:
                continue
            sub = df_seed[df_seed["method"] == key].sort_values("seed")
            c = sub[f"{tkey}_cost"].to_numpy(dtype=float)
            h = int(sub[f"{tkey}_hit"].sum())
            diff = float(np.mean(c - syn_c))
            p = np.nan if key == "synbo" else float(signed_rank_exact(np.rint(c - syn_c))["p_raw"])
            st = "" if np.isnan(p) else stars(p)
            hv100 = float(sub["final_hv_pct"].mean())
            summary_rows.append(dict(
                target=tkey, target_desc=desc, method_key=key, method=label, n=len(c),
                mean_experiments=round(float(c.mean()), 2), median_experiments=round(float(np.median(c)), 1),
                hits=h, extra_vs_synbo=round(diff, 2), p_raw=p, stars=st, mean_hv_at_100_pct=round(hv100, 2),
            ))
            p_str = "   —   " if np.isnan(p) else f"{p:.4g}"
            print(f"  {label:20s} | mean={c.mean():6.2f} | med={np.median(c):5.1f} | hits={h:3d}/100 | extra={diff:+6.2f} | p={p_str:9s} {st:3s} | HV@100={hv100:5.2f}%")

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "cha_mo_summary.csv", index=False)

    # 2x2 Kernel x Representation ablation summary
    ab_rows = []
    if all(k in trajs for k in ("synbo", "std", "synbo_oh", "std_oh")):
        print("\n=== 2x2 KERNEL x REPRESENTATION ABLATION ON CHA-MO ===")
        for tkey in ["y85_c006", "y90_c010", "y80_c005", "hv_95", "hv_98", "hv_99"]:
            vals = {k: df_seed[df_seed["method"] == k].sort_values("seed")[f"{tkey}_cost"].to_numpy(float) for k in ("synbo", "std", "synbo_oh", "std_oh")}
            hits = {k: int(df_seed[df_seed["method"] == k][f"{tkey}_hit"].sum()) for k in ("synbo", "std", "synbo_oh", "std_oh")}
            p_desc = float(signed_rank_exact(np.rint(vals["synbo"] - vals["std"]))["p_raw"])
            p_oh = float(signed_rank_exact(np.rint(vals["synbo_oh"] - vals["std_oh"]))["p_raw"])
            p_syn_vs_stdoh = float(signed_rank_exact(np.rint(vals["synbo"] - vals["std_oh"]))["p_raw"])
            ab_rows.append(dict(
                target=tkey,
                synbo_desc=round(vals["synbo"].mean(), 2), synbo_desc_hits=hits["synbo"],
                std_desc=round(vals["std"].mean(), 2), std_desc_hits=hits["std"],
                diff_desc=round((vals["synbo"] - vals["std"]).mean(), 2), p_desc=p_desc,
                synbo_oh=round(vals["synbo_oh"].mean(), 2), synbo_oh_hits=hits["synbo_oh"],
                std_oh=round(vals["std_oh"].mean(), 2), std_oh_hits=hits["std_oh"],
                diff_oh=round((vals["synbo_oh"] - vals["std_oh"]).mean(), 2), p_oh=p_oh,
                diff_synbo_desc_vs_std_oh=round((vals["synbo"] - vals["std_oh"]).mean(), 2), p_synbo_desc_vs_std_oh=p_syn_vs_stdoh,
            ))
            print(f"  {tkey:10s} | desc: SynBO={vals['synbo'].mean():.2f}({hits['synbo']}) vs std={vals['std'].mean():.2f}({hits['std']}) [d={(vals['synbo']-vals['std']).mean():+.2f}, p={p_desc:.4g}]"
                  f" | OH: SynBO={vals['synbo_oh'].mean():.2f}({hits['synbo_oh']}) vs std={vals['std_oh'].mean():.2f}({hits['std_oh']}) [d={(vals['synbo_oh']-vals['std_oh']).mean():+.2f}, p={p_oh:.4g}]")
        pd.DataFrame(ab_rows).to_csv(TABLES_DIR / "cha_mo_2x2_ablation.csv", index=False)

    # Exact LP separability for CHA-MO primary target (y>=85, c<=0.06)
    sys.path.insert(0, str(REPO / "benchmark/ablation"))
    import run_target_separability as sep_mod
    prim_mask = point_targets["y85_c006"][1]
    xor_rects = sep_mod.count_xor_rectangles(codes, prim_mask)
    sep_rows = []
    print(f"\n=== CHA-MO LP TARGET SEPARABILITY (yield>=85 & cost<=0.06, 9 hits, XOR={xor_rects}) ===")
    for order in (1, 2, 3):
        is_sep, ncols, sec = sep_mod.check_lp(codes, prim_mask, order)
        sep_rows.append(dict(target="y85_c006", order=order, lp_columns=ncols, separable=is_sep, xor_rectangles=xor_rects))
        print(f"  Order-{order}: separable={is_sep} (cols={ncols})")
    pd.DataFrame(sep_rows).to_csv(TABLES_DIR / "cha_mo_separability.csv", index=False)

    b_hv = np.arange(2, 101, 2)
    mean_hv_data = {"experiments": b_hv}
    for key, _ in MAIN_METHODS:
        if key in hv_curves:
            mean_hv_data[key] = np.round(hv_curves[key].mean(axis=0), 4)
    mean_hv_df = pd.DataFrame(mean_hv_data)
    mean_hv_df.to_csv(TABLES_DIR / "mean_hv_curves.csv", index=False)

    plot_cha_biobjective(y_all, c_all, prim_mask, pareto_mask, df_seed, df_sum, mean_hv_df)


if __name__ == "__main__":
    main()
