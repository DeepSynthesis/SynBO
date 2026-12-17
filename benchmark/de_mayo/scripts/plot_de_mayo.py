"""Plot asymmetric de Mayo prospective wet-lab benchmark figures from recorded traces and attribution tables.

Generates under benchmark/de_mayo/figures/:
  - campaign_progress.{png,svg}: HV(0,0) and best e.e. trajectories (Human sequential vs. SynBO B0-B10)
  - bo_pareto_front.{png,svg}: SynBO bi-objective yield-e.e. Pareto frontier evolution across 55 reactions
  - importance_comparison.{png,svg}: Post-hoc HCGP factor importance for yield and e.e.
  - exploration_and_attribution.{png,pdf}: CPA x Lewis acid exploration map and factor/pairwise shares

Run from the repository root after activating .venv:
    source .venv/bin/activate
    python benchmark/de_mayo/scripts/plot_de_mayo.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = CASE_DIR / "figures"

C_SYNBO = "#2B7EB8"
C_BLUE_DARK = "#174B73"
C_CRIMSON = "#D53E50"
C_CRIMSON_DK = "#961E31"
C_HUMAN_RT = "#8C96A0"
C_DARK = "#1A1A1A"
C_MUTED = "#52606D"
C_GRID = "#ECEFF3"

BLUE_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "de_mayo_blue_seq", ["#D9ECF8", "#7FB7DE", "#2B7EB8", "#164A73"]
)


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.1,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str, exts: tuple[str, ...] = ("png", "svg")) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        kw = {"dpi": 350} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.06, facecolor="white", **kw)
    plt.close(fig)
    print(f"Saved {OUT_DIR / stem}.{{{','.join(exts)}}}")


def hv_2d_norm(pts) -> float:
    valid = [(float(a), float(b)) for a, b in pts if a > 0 and b > 0]
    if not valid:
        return 0.0
    nd = []
    for a, b in sorted(valid, key=lambda t: (-t[0], -t[1])):
        if not nd or b > nd[-1][1]:
            nd.append((a, b))
    nd.reverse()
    hv, px = 0.0, 0.0
    for a, b in nd:
        hv += (a - px) * b
        px = a
    return hv / 10000.0


def pareto_step_xy(pts) -> tuple[list[float], list[float]]:
    valid = [(float(x), float(y)) for x, y in pts if x > 0 and y > 0]
    if not valid:
        return [0.0], [0.0]
    nd = []
    for x, y in sorted(valid, key=lambda t: (-t[0], -t[1])):
        if not nd or y > nd[-1][1]:
            nd.append((x, y))
    nd.reverse()
    xs = [0.0]
    ys = [nd[0][1]]
    for x, y in nd:
        xs.extend([x, x])
        ys.extend([ys[-1], y])
    xs.append(nd[-1][0])
    ys.append(0.0)
    return xs, ys


def plot_campaign_progress(syn: pd.DataFrame, hum_u: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(4.8, 4.2), dpi=300)
    gs = gridspec.GridSpec(2, 1, left=0.14, right=0.97, top=0.92, bottom=0.12, height_ratios=[1.05, 0.95], hspace=0.16)
    ax_hv = fig.add_subplot(gs[0])
    ax_e = fig.add_subplot(gs[1], sharex=ax_hv)

    s_x, s_hv, s_e = [], [], []
    for _, g in syn.groupby("batch", sort=True):
        end_n = int(g["exp_id"].max())
        cum = syn[syn["exp_id"] <= end_n]
        s_x.append(end_n)
        s_hv.append(hv_2d_norm(zip(cum["yield"], cum["ee"])))
        s_e.append(float(cum["ee"].max()))
    s_x, s_hv, s_e = np.array(s_x), np.array(s_hv), np.array(s_e)

    h_x = np.arange(1, len(hum_u) + 1)
    h_hv = np.array([
        hv_2d_norm(zip(hum_u["yield"].iloc[:i], hum_u["ee_filled_zero"].iloc[:i]))
        for i in range(1, len(hum_u) + 1)
    ])
    h_e = np.maximum.accumulate(hum_u["ee_filled_zero"].to_numpy(dtype=np.float64))
    rt_count = int((hum_u["temperature_c"] == 25.0).sum())

    for ax in (ax_hv, ax_e):
        ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color=C_GRID)
        ax.set_axisbelow(True)

    ax_hv.step(h_x[:rt_count], h_hv[:rt_count], where="post", color=C_HUMAN_RT, linewidth=1.7, zorder=3,
               label="Human sequential (25 °C, exp 1–69)")
    ax_hv.step(h_x[rt_count - 1:], h_hv[rt_count - 1:], where="post", color=C_CRIMSON, linewidth=1.75, zorder=3.2,
               label="Human refinement (15 to −15 °C, exp 70–84)")
    ax_hv.step(s_x, s_hv, where="post", color=C_SYNBO, linewidth=2.2, zorder=4,
               label="SynBO batch-end B0–B10 (−10 °C)")
    ax_hv.scatter(s_x, s_hv, s=22, color=C_SYNBO, edgecolor="white", linewidth=0.55, zorder=5)
    ax_hv.scatter([55], [s_hv[-1]], s=95, marker="*", facecolor=C_SYNBO, edgecolor="#111111", linewidth=0.65, zorder=6)
    ax_hv.scatter([83], [h_hv[82]], s=85, marker="*", facecolor=C_CRIMSON, edgecolor="#111111", linewidth=0.65, zorder=6)
    ax_hv.text(55.0, s_hv[-1] + 0.075, "0.837 (B10)", fontsize=6.9, fontweight="bold", color=C_BLUE_DARK, ha="center")
    ax_hv.text(80.5, h_hv[82] + 0.075, "0.874 (#83)", fontsize=6.8, fontweight="bold", color=C_CRIMSON_DK, ha="center")
    ax_hv.set_ylim(-0.04, 1.12)
    ax_hv.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_hv.set_ylabel("Norm. HV (0, 0)")
    ax_hv.set_title("Bi-objective hypervolume and e.e. progress", loc="left", fontweight="bold", color=C_DARK, pad=7)
    plt.setp(ax_hv.get_xticklabels(), visible=False)
    ax_hv.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), frameon=True, facecolor="white",
                 framealpha=0.95, edgecolor="#DCE3EA", fontsize=6.3, handlelength=1.5,
                 labelspacing=0.24, borderpad=0.32)

    ax_e.axhline(90, color="#B0BAC4", linestyle="--", linewidth=0.7, alpha=0.8, zorder=1)
    ax_e.step(h_x[:rt_count], h_e[:rt_count], where="post", color=C_HUMAN_RT, linewidth=1.7, zorder=3)
    ax_e.step(h_x[rt_count - 1:], h_e[rt_count - 1:], where="post", color=C_CRIMSON, linewidth=1.75, zorder=3.2)
    ax_e.step(s_x, s_e, where="post", color=C_SYNBO, linewidth=2.2, zorder=4)
    ax_e.scatter(s_x, s_e, s=22, color=C_SYNBO, edgecolor="white", linewidth=0.55, zorder=5)
    ax_e.scatter([55], [93], s=95, marker="*", facecolor=C_SYNBO, edgecolor="#111111", linewidth=0.65, zorder=6)
    ax_e.scatter([83], [93], s=85, marker="*", facecolor=C_CRIMSON, edgecolor="#111111", linewidth=0.65, zorder=6)
    ax_e.text(35, 100.5, "93% (B6)", fontsize=6.9, fontweight="bold", color=C_BLUE_DARK, ha="center")
    ax_e.text(80.5, 100.5, "93% (#83)", fontsize=6.8, fontweight="bold", color=C_CRIMSON_DK, ha="center")
    ax_e.set_xlim(0, 88)
    ax_e.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax_e.set_ylim(-5, 115)
    ax_e.set_yticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Completed unique experiments")
    ax_e.set_ylabel("Best e.e. (%)")

    save_fig(fig, "campaign_progress")


def plot_bo_pareto(syn: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 4.25), dpi=300)
    plt.subplots_adjust(left=0.13, right=0.96, top=0.91, bottom=0.13)

    fx, fy = pareto_step_xy(zip(syn["yield"], syn["ee"]))
    poly_pts = [(0.0, 0.0)] + list(zip(fx, fy)) + [(0.0, 0.0)]
    ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#EDF5FB", edgecolor="none", alpha=0.72, zorder=0))

    for b_num, col, ls, lw, lbl in [
        (2, "#A8CBE5", "--", 0.95, "B2 front"),
        (5, "#67A3D0", "--", 1.05, "B5 front"),
        (8, "#2C77AE", "-.", 1.20, "B8 front"),
        (10, C_BLUE_DARK, "-", 1.80, "B10 final front"),
    ]:
        sub = syn[syn["batch"] <= b_num]
        px, py = pareto_step_xy(zip(sub["yield"], sub["ee"]))
        ax.plot(px, py, color=col, linestyle=ls, linewidth=lw, alpha=0.92,
                zorder=2.2 if b_num < 10 else 3.5, label=lbl)

    b0 = syn[syn["batch"] == 0]
    bo = syn[syn["batch"] >= 1]
    sc = ax.scatter(bo["yield"], bo["ee"], c=bo["batch"], cmap=BLUE_SEQ_CMAP, vmin=0, vmax=10,
                    s=48, marker="o", edgecolor="white", linewidth=0.65, zorder=4.5)
    ax.scatter(b0["yield"], b0["ee"], s=52, marker="s", facecolor="#DCEAF5", edgecolor=C_SYNBO,
               linewidth=1.0, zorder=4.8, label="B0 init (LHS)")
    ax.scatter([90], [93], s=195, marker="*", facecolor=C_SYNBO, edgecolor="#111111", linewidth=0.85, zorder=7)
    ax.text(88.5, 99.5, "90% yield, 93% e.e. (B10)", fontsize=7.2, fontweight="bold",
            color=C_BLUE_DARK, ha="right", va="bottom", zorder=7)

    cax = ax.inset_axes([0.05, 0.77, 0.27, 0.032])
    cb = plt.colorbar(sc, cax=cax, orientation="horizontal", ticks=[1, 5, 10])
    cb.ax.tick_params(labelsize=6.4, length=2, pad=1)
    cb.outline.set_linewidth(0.55)
    cb.set_label("SynBO batch (B1–B10)", fontsize=6.5, color=C_DARK, labelpad=2)

    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.02), frameon=True, facecolor="white",
              framealpha=0.95, edgecolor="#DCE3EA", fontsize=6.5, handlelength=1.6,
              labelspacing=0.26, borderpad=0.32)
    ax.set_xlim(-4, 102)
    ax.set_ylim(-4, 107)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Yield (%)")
    ax.set_ylabel("Enantiomeric excess, e.e. (%)")
    ax.set_title("SynBO Pareto frontier evolution (55 reactions, −10 °C)", loc="left", fontweight="bold", color=C_DARK, pad=7)
    ax.grid(True, linestyle=":", linewidth=0.55, color=C_GRID)
    ax.set_axisbelow(True)

    save_fig(fig, "bo_pareto_front")


def plot_importance_comparison() -> None:
    bo_y = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_factors_yield.csv").set_index("factor")
    bo_e = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_factors_ee.csv").set_index("factor")

    order = ["CPA", "Solvent", "Lewis_acid", "reactant2_eq"]
    labels = ["CPA", "Solvent", "Lewis acid", "Styrene eq."]
    y_pos = np.arange(len(order))[::-1]
    h = 0.35

    bo_vals_y = [bo_y.loc[f, "physical_marginal_share"] * 100.0 for f in order]
    bo_vals_e = [bo_e.loc[f, "physical_marginal_share"] * 100.0 for f in order]

    fig, ax = plt.subplots(figsize=(4.8, 3.5), dpi=300)
    plt.subplots_adjust(left=0.19, right=0.95, top=0.88, bottom=0.15)
    ax.barh(y_pos + h / 2, bo_vals_y, height=h, color=C_SYNBO, edgecolor="white", linewidth=0.6, zorder=2.5, label="Yield")
    ax.barh(y_pos - h / 2, bo_vals_e, height=h, color=C_CRIMSON, alpha=0.90, edgecolor="white", linewidth=0.6, zorder=2.5, label="e.e.")
    for yp, by, be in zip(y_pos, bo_vals_y, bo_vals_e):
        ax.text(by + 1.0, yp + h / 2, f"{by:.1f}%", va="center", ha="left", fontsize=7.1, color=C_BLUE_DARK, fontweight="semibold")
        ax.text(be + 1.0, yp - h / 2, f"{be:.1f}%", va="center", ha="left", fontsize=7.1, color=C_CRIMSON_DK, fontweight="semibold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_xlim(0, 55)
    ax.set_xticks([0, 15, 30, 45])
    ax.set_xlabel("Normalized factor importance (%)")
    ax.set_title("Post-hoc HCGP factor importance (55 BO reactions)", loc="left", fontweight="bold", color=C_DARK, pad=8)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.55, color=C_GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.05), frameon=True, facecolor="white",
              framealpha=0.95, edgecolor="#DCE3EA", fontsize=7.2, handlelength=1.4, labelspacing=0.30, borderpad=0.38)

    save_fig(fig, "importance_comparison")


def plot_exploration_and_attribution(syn: pd.DataFrame, hum_u: pd.DataFrame) -> None:
    fy = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_factors_yield.csv")
    fe = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_factors_ee.csv")
    py = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_pairs_yield.csv")
    pe = pd.read_csv(CASE_DIR / "results/de_mayo_attribution_pairs_ee.csv")

    fig = plt.figure(figsize=(10.5, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.15, 0.95], wspace=0.30, hspace=0.42)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    def parse_idx(s: str) -> int:
        return int(str(s).split("_")[-1])

    hum_pairs = set(zip(hum_u["Lewis_acid"].map(parse_idx), hum_u["CPA"].map(parse_idx)))
    for la_i, cpa_i in hum_pairs:
        ax_a.add_patch(plt.Rectangle((la_i - 0.45, cpa_i - 0.45), 0.90, 0.90,
                                     facecolor="#F9DCE1", edgecolor=C_CRIMSON, lw=0.8, zorder=2))

    syn_c = syn.copy()
    syn_c["la_i"] = syn_c["Lewis_acid"].map(parse_idx)
    syn_c["cpa_i"] = syn_c["CPA"].map(parse_idx)
    grp = syn_c.groupby(["la_i", "cpa_i"]).agg(cnt=("ee", "size"), max_ee=("ee", "max")).reset_index()
    sc = ax_a.scatter(grp["la_i"], grp["cpa_i"], s=28 + 26 * grp["cnt"], c=grp["max_ee"],
                      cmap=BLUE_SEQ_CMAP, vmin=0, vmax=95, edgecolors="#174B73", linewidths=0.75, zorder=4)
    ax_a.scatter([21], [1], marker="*", s=165, facecolor=C_CRIMSON, edgecolor="#111111", lw=0.7, zorder=6)
    ax_a.scatter([21], [7], marker="*", s=165, facecolor="#E59F24", edgecolor="#111111", lw=0.7, zorder=6)

    ax_a.annotate("Human opt (CPA-1, Zr-1)\n93% yield, 93% e.e.", xy=(20.5, 1.0), xytext=(2.8, 4.1),
                  fontsize=6.7, color=C_CRIMSON_DK, fontweight="bold", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_CRIMSON, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=C_CRIMSON_DK, lw=0.8))
    ax_a.annotate("Initial manual CPA screen:\n" + r"CPA-7 + $\mathrm{ZrCl}_4$ (6% e.e.)" + "\ndiscarded by OFAT",
                  xy=(1.4, 7.0), xytext=(2.6, 14.3), fontsize=6.5, color=C_CRIMSON_DK, zorder=8,
                  bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_CRIMSON, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=C_CRIMSON_DK, lw=0.8))
    ax_a.annotate("SynBO opt (CPA-7, Zr-1)\n90% yield, 93% e.e.", xy=(20.5, 7.3), xytext=(11.2, 12.1),
                  fontsize=6.7, color=C_BLUE_DARK, fontweight="bold", zorder=8,
                  bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_SYNBO, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=C_BLUE_DARK, lw=0.8))
    ax_a.text(7.2, 19.3, "0 / 55 four-factor overlap\n(distinct catalytic optima)", ha="center", va="center",
              fontsize=6.6, color=C_DARK, zorder=8, bbox=dict(boxstyle="round,pad=0.24", fc="#F4F7FA", ec="#CBD5E1", lw=0.6))

    ax_a.set_xlim(0.3, 21.8)
    ax_a.set_ylim(25.2, 0.2)
    ax_a.set_xticks([1, 5, 10, 15, 21])
    ax_a.set_xticklabels([r"LA-1" + "\n" + r"($\mathrm{ZrCl}_4$)", "LA-5", "LA-10", "LA-15", "LA-21\n(Zr-1)"])
    ax_a.set_yticks([1, 5, 7, 10, 15, 20, 24])
    ax_a.set_yticklabels(["CPA-1", "CPA-5", "CPA-7", "CPA-10", "CPA-15", "CPA-20", "CPA-24"])
    ax_a.set_xlabel("Lewis acid candidate (1–21)")
    ax_a.set_ylabel("Chiral phosphoric acid (CPA 1–24)")
    ax_a.set_title("CPA × Lewis acid sampling: escaping OFAT lock-in", loc="left", fontweight="bold", pad=6)
    ax_a.grid(color="#EFF3F7", lw=0.5, zorder=0)

    handles_a = [
        Patch(facecolor="#F9DCE1", edgecolor=C_CRIMSON, lw=0.8, label="Human OFAT (L-shaped)"),
        Line2D([0], [0], ls="none", marker="o", ms=5.5, mfc=C_SYNBO, mec="#174B73", mew=0.7, label="SynBO (size by trials)"),
    ]
    ax_a.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(0.06, 0.04), frameon=True,
                facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.5)
    cax = ax_a.inset_axes([0.58, 0.12, 0.36, 0.042])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 45, 90])
    cb.ax.tick_params(labelsize=6.4, length=2)
    cb.set_label("SynBO cell max e.e. (%)", fontsize=6.5, labelpad=1.5)
    ax_a.text(-0.12, 1.03, "a", transform=ax_a.transAxes, fontsize=11.0, fontweight="bold", color="#111111", va="bottom", ha="left")

    f_names = ["CPA", "Solvent", "Lewis_acid", "reactant2_eq"]
    f_lbls = ["CPA", "Solvent", "Lewis acid", "Styrene equiv"]
    vy = [100.0 * fy.set_index("factor").loc[k, "physical_marginal_share"] for k in f_names]
    ve = [100.0 * fe.set_index("factor").loc[k, "physical_marginal_share"] for k in f_names]
    yb = np.arange(len(f_names))
    hb = 0.36
    ax_b1.barh(yb - hb / 2, vy, height=hb, color=C_SYNBO, label="Yield")
    ax_b1.barh(yb + hb / 2, ve, height=hb, color=C_CRIMSON, label="e.e.")
    for i, (a, b) in enumerate(zip(vy, ve)):
        ax_b1.text(a + 0.8, i - hb / 2, f"{a:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_BLUE_DARK)
        ax_b1.text(b + 0.8, i + hb / 2, f"{b:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_CRIMSON_DK)
    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels(f_lbls)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 56)
    ax_b1.set_xticks([0, 15, 30, 45])
    ax_b1.set_xlabel("Marginal variance share (%)")
    ax_b1.set_title("Post-hoc HCGP attribution (55 wet-lab runs)", loc="left", fontweight="bold", pad=6)
    ax_b1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)
    ax_b1.grid(axis="x", color=C_GRID, lw=0.6, zorder=0)
    ax_b1.text(-0.18, 1.06, "b", transform=ax_b1.transAxes, fontsize=11.0, fontweight="bold", color="#111111", va="bottom", ha="left")

    pair_col = "pair" if "pair" in py.columns else py.columns[1]
    share_col = [c for c in py.columns if "physical" in c and "share" in c][0]
    py_d = py.set_index(pair_col)[share_col].to_dict()
    pe_d = pe.set_index(pair_col)[share_col].to_dict()
    top_pairs = sorted(py_d.keys(), key=lambda k: py_d[k] + pe_d.get(k, 0), reverse=True)[:3]
    p_lbls = [k.replace("|", " × ").replace("Lewis_acid", "Lewis acid") for k in top_pairs]
    pvy = [100.0 * py_d[k] for k in top_pairs]
    pve = [100.0 * pe_d[k] for k in top_pairs]
    yp = np.arange(len(top_pairs))
    ax_b2.barh(yp - hb / 2, pvy, height=hb, color=C_SYNBO)
    ax_b2.barh(yp + hb / 2, pve, height=hb, color=C_CRIMSON)
    for i, (a, b) in enumerate(zip(pvy, pve)):
        ax_b2.text(a + 0.5, i - hb / 2, f"{a:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_BLUE_DARK)
        ax_b2.text(b + 0.5, i + hb / 2, f"{b:.1f}%", va="center", ha="left", fontsize=6.8, fontweight="bold", color=C_CRIMSON_DK)
    ax_b2.set_yticks(yp)
    ax_b2.set_yticklabels(p_lbls)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 29)
    ax_b2.set_xticks([0, 10, 20])
    ax_b2.set_xlabel("2nd-order pairwise interaction share (%)")
    ax_b2.grid(axis="x", color=C_GRID, lw=0.6, zorder=0)
    ax_b2.text(28.5, 2.35, "Total 2nd-order share:\nYield 52.6% · e.e. 51.3%", ha="right", va="bottom",
               fontsize=6.4, color=C_MUTED, bbox=dict(boxstyle="round,pad=0.22", fc="#F4F7FA", ec="#CBD5E1", lw=0.55))

    save_fig(fig, "exploration_and_attribution", exts=("png", "pdf"))


def main() -> None:
    set_style()
    syn = pd.read_csv(CASE_DIR / "synbo_trace/synbo_trace_55.csv")
    hum_full = pd.read_csv(CASE_DIR / "human_trace/human_trace_full.csv")
    hum_u = hum_full[~hum_full["is_repeat_anchor"].astype(bool)].reset_index(drop=True)

    plot_campaign_progress(syn, hum_u)
    plot_bo_pareto(syn)
    plot_importance_comparison()
    plot_exploration_and_attribution(syn, hum_u)


if __name__ == "__main__":
    main()
