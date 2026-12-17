"""Plot extended post-hoc interpretability diagnostics across CHA, Suzuki, and sparse C-N 29k.

Run from the repository root after activating .venv:
    source .venv/bin/activate
    python benchmark/interpretability/plot_attribution_diagnostics.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INTERP_DIR = Path(__file__).resolve().parent
RES_DIR = INTERP_DIR / "results"
OUT_DIR = INTERP_DIR / "figures"

C_SYNBO = "#2B7EB8"
C_SYNBO_DARK = "#174B73"
C_STD = "#78BBE4"
C_BODI = "#389B70"
C_CRIMSON = "#D53E50"
C_OFAT = "#B8BDC2"
C_RANDOM = "#4B4B4B"
C_DARK = "#1A1A1A"
C_GRID = "#ECEFF3"

ROSE_CMAP = LinearSegmentedColormap.from_list(
    "rose_seq", ["#FDF8F9", "#F7D9DF", "#EB9EAA", "#D53E50", "#8E1B31"]
)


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


def emp_cdf(costs: np.ndarray, hits: np.ndarray, xs: np.ndarray) -> np.ndarray:
    n = len(costs)
    return np.array([100.0 * np.sum(hits & (costs <= x)) / n for x in xs])


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cha_s = pd.read_csv(RES_DIR / "cha/summary.csv")
    suz_s = pd.read_csv(RES_DIR / "suzuki/summary.csv")
    cn_s = pd.read_csv(RES_DIR / "cn_29k/summary.csv")
    cha_dual = pd.read_csv(RES_DIR / "cha/dual_objective_runs.csv")
    suz_fp = pd.read_csv(RES_DIR / "suzuki/factor_profiles_marginal.csv")
    suz_pp = pd.read_csv(RES_DIR / "suzuki/pair_profiles.csv")
    suz_ref = pd.read_csv(RES_DIR / "suzuki/reference_yield.csv")
    cn_att = pd.read_csv(RES_DIR / "cn_29k/attainment_runs.csv")

    m_order = [
        ("SynBO_HCGP", "SynBO (HCGP)", C_SYNBO, "o", 2.0, 4.2, 6),
        ("SynBO_std", "SynBO (std)", C_STD, "s", 1.55, 3.8, 5),
        ("RF", "RF (BO data)", C_CRIMSON, "^", 1.45, 3.8, 4),
        ("Random_HCGP", "Random (HCGP)", C_RANDOM, "d", 1.35, 3.6, 3),
        ("OFAT_HCGP", "OFAT (HCGP)", C_OFAT, "v", 1.35, 3.6, 2),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.8))

    row1_cfg = [
        (axes[0, 0], cha_s, "marg_rho_mean"),
        (axes[0, 1], suz_s, "marg_rho_mean"),
        (axes[0, 2], cn_s, "factor_rho_mean"),
    ]
    for ax, df_s, mu_c in row1_cfg:
        for m, name, col, mk, lw, ms, zo in m_order:
            sub = df_s[df_s["method"] == m].sort_values("n")
            ax.plot(sub["n"], sub[mu_c], color=col, lw=lw, ls="-", marker=mk, ms=ms,
                    mec="white", mew=0.35, zorder=zo, label=name)
        ax.set_xlabel("Completed experiments", labelpad=3)
        ax.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)
    axes[0, 0].set_ylabel("Factor-ranking Spearman ρ", labelpad=4)

    ax_d = axes[1, 0]
    d40 = cha_dual[cha_dual["n"] == 40]
    for _, r in d40.iterrows():
        ax_d.plot([0, 1], [r["yield_alpha2"], r["cost_alpha2"]], color=C_STD, lw=0.6, alpha=0.45, zorder=1)
        ax_d.plot([2.2, 3.2], [r["yield_temp"], r["cost_temp"]], color=C_BODI, lw=0.6, alpha=0.38, zorder=1)
    ax_d.scatter(np.zeros(len(d40)), d40["yield_alpha2"], s=14, color=C_SYNBO, alpha=0.75, zorder=2)
    ax_d.scatter(np.ones(len(d40)), d40["cost_alpha2"], s=14, color=C_BODI, alpha=0.75, zorder=2)
    ax_d.scatter(np.full(len(d40), 2.2), d40["yield_temp"], s=14, color=C_SYNBO, alpha=0.75, zorder=2)
    ax_d.scatter(np.full(len(d40), 3.2), d40["cost_temp"], s=14, color=C_BODI, alpha=0.75, zorder=2)
    c_bright_blue = "#2CAFFB"
    ax_d.plot([0, 1], [d40["yield_alpha2"].mean(), d40["cost_alpha2"].mean()], color=C_SYNBO_DARK, lw=2.0,
              marker="o", ms=6.2, mfc=c_bright_blue, mec="white", mew=1.0, zorder=4)
    ax_d.plot([2.2, 3.2], [d40["yield_temp"].mean(), d40["cost_temp"].mean()], color=C_SYNBO_DARK, lw=2.0,
              marker="o", ms=6.2, mfc=c_bright_blue, mec="white", mew=1.0, zorder=4)
    ax_d.axvline(1.6, color="#D5DCE2", lw=0.8, zorder=0)
    ax_d.set_xticks([0, 1, 2.2, 3.2])
    ax_d.set_xticklabels(["Yield\n" + r"($\alpha_2$)", "Cost\n" + r"($\alpha_2$)", "Yield\n(Temp.)", "Cost\n(Temp.)"])
    ax_d.set_ylim(-0.02, 0.42)
    ax_d.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_d.set_ylabel("Learned value", labelpad=4)
    ax_d.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    ax_e = axes[1, 1]
    f1 = suz_ref[suz_ref["order"] == 1].set_index("term")["var_fraction_12"].to_dict()
    true_m = dict(f1)
    for _, r in suz_ref[suz_ref["order"] == 2].iterrows():
        a, b = r["term"].split("|")
        true_m[a] += 0.5 * r["var_fraction_12"]
        true_m[b] += 0.5 * r["var_fraction_12"]
    f_keys = ["reactant1", "reactant2", "ligand", "solvent", "base"]
    f_disp = ["Reactant 1", "Reactant 2", "Ligand", "Solvent", "Base"]
    fp80 = suz_fp[suz_fp["n"] == 80]
    syn_v = [100.0 * fp80[(fp80["method"] == "SynBO_HCGP") & (fp80["factor"] == k)]["mean"].iloc[0] for k in f_keys]
    rf_v = [100.0 * fp80[(fp80["method"] == "RF") & (fp80["factor"] == k)]["mean"].iloc[0] for k in f_keys]
    ref_v = [100.0 * true_m[k] for k in f_keys]
    xe = np.arange(len(f_keys))
    we = 0.34
    ax_e.bar(xe - we / 2, syn_v, width=we, color=C_SYNBO, label="SynBO (HCGP)", zorder=3)
    ax_e.bar(xe + we / 2, rf_v, width=we, color=C_CRIMSON, label="RF (BO data)", zorder=3)
    ax_e.scatter(xe, ref_v, marker="D", s=46, facecolor=c_bright_blue, edgecolor="white", linewidth=1.0, zorder=5, label="Exact fANOVA")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(f_disp, rotation=22, ha="right")
    ax_e.set_ylim(0, 50)
    ax_e.set_ylabel("Marginal variance share (%)", labelpad=4)
    ax_e.legend(loc="upper right", frameon=False, fontsize=7.0, handletextpad=0.5)
    ax_e.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    ax_f = axes[1, 2]
    p_order = ["reactant1", "ligand", "reactant2", "solvent", "base"]
    p_short = ["R1", "Lig.", "R2", "Solv.", "Base"]
    mat = np.full((5, 5), np.nan)
    ref_p = suz_ref[suz_ref["order"] == 2].set_index("term")["var_fraction_12"].to_dict()
    pp80 = suz_pp[(suz_pp["n"] == 80) & (suz_pp["method"] == "SynBO_HCGP")].set_index("pair")["mean"].to_dict()
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            k1 = f"{p_order[i]}|{p_order[j]}"
            k2 = f"{p_order[j]}|{p_order[i]}"
            val = (ref_p.get(k1, ref_p.get(k2, 0.0)) if i < j else pp80.get(k1, pp80.get(k2, 0.0))) * 100.0
            mat[i, j] = val
    ax_f.imshow(mat, cmap=ROSE_CMAP, vmin=0, vmax=11.0, aspect="equal")
    for i in range(5):
        for j in range(5):
            if i == j:
                ax_f.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F3F5F8", edgecolor="none"))
            else:
                v = mat[i, j]
                ax_f.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.1,
                          fontweight="bold" if v >= 6.0 else "normal",
                          color="white" if v >= 6.5 else C_DARK)
    ax_f.plot([-0.5, 4.5], [-0.5, 4.5], color="#333333", lw=0.85)
    ax_f.set_xticks(range(5))
    ax_f.set_xticklabels(p_short)
    ax_f.set_yticks(range(5))
    ax_f.set_yticklabels(p_short)
    ax_f.spines["top"].set_visible(True)
    ax_f.spines["right"].set_visible(True)

    ax_g = axes[2, 0]
    for m, name, col, mk, lw, ms, zo in m_order:
        sub = cn_s[cn_s["method"] == m].sort_values("n")
        ax_g.plot(sub["n"], 100.0 * sub["top1_pair_mean"], color=col, lw=lw, ls="-",
                  marker=mk, ms=ms, mec="white", mew=0.35, zorder=zo)
    ax_g.set_xlabel("Completed experiments", labelpad=3)
    ax_g.set_ylabel("Top-1 pair hit rate (%)", labelpad=4)
    ax_g.set_ylim(-2, 62)
    ax_g.set_yticks([0, 20, 40, 60])
    ax_g.spines["left"].set_bounds(0, 60)
    ax_g.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    ax_h = axes[2, 1]
    xs_cn = np.arange(0, 101, 2)
    for strat, lbl, col, lw, mk in [("SynBO", "SynBO", C_SYNBO, 2.05, "o"),
                                    ("OFAT", "OFAT", C_OFAT, 1.45, "v"),
                                    ("Random", "Random", C_RANDOM, 1.45, "d")]:
        sub = cn_att[cn_att["strategy"] == strat]
        ys = emp_cdf(sub["capped_experiments"].to_numpy(), sub["hit"].astype(bool).to_numpy(), xs_cn)
        ax_h.plot(xs_cn, ys, color=col, lw=lw, ls="-", marker=mk, ms=3.6, markevery=[10, 25, 40, 48],
                  mec="white", mew=0.35, label=lbl)
    ax_h.set_xlim(0, 100)
    ax_h.set_ylim(-2, 82)
    ax_h.set_yticks([0, 20, 40, 60, 80])
    ax_h.spines["left"].set_bounds(0, 80)
    ax_h.set_xlabel("Completed experiments", labelpad=3)
    ax_h.set_ylabel("Top-0.5% attainment (%)", labelpad=4)
    ax_h.legend(loc="upper left", frameon=False, fontsize=7.0, handletextpad=0.5)
    ax_h.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    ax_i = axes[2, 2]
    for m, lbl, col, lw, mk in [("SynBO_HCGP", "SynBO", C_SYNBO, 2.05, "o"),
                                ("OFAT_HCGP", "OFAT", C_OFAT, 1.45, "v"),
                                ("Random_HCGP", "Random", C_RANDOM, 1.45, "d")]:
        sub = cn_s[cn_s["method"] == m].sort_values("n")
        ax_i.plot(sub["n"], 100.0 * sub["nonzero_frac_mean"], color=col, lw=lw, ls="-",
                  marker=mk, ms=4.2, mec="white", mew=0.35, label=lbl)
    ax_i.axhline(31.4, color="#94A3B8", ls="--", lw=0.9, zorder=0, label="Library base rate")
    ax_i.set_ylim(22, 78)
    ax_i.set_yticks([30, 40, 50, 60, 70])
    ax_i.set_xlabel("Completed experiments", labelpad=3)
    ax_i.set_ylabel("Non-zero yield reactions (%)", labelpad=4)
    ax_i.legend(loc="upper left", frameon=False, fontsize=7.0, handletextpad=0.5)
    ax_i.grid(axis="y", color=C_GRID, lw=0.6, zorder=0)

    handles = [
        Line2D([0], [0], color=col, lw=lw, ls="-", marker=mk, ms=ms + 0.4, mec="white", mew=0.35, label=name)
        for _, name, col, mk, lw, ms, _ in m_order
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=5, frameon=False, columnspacing=1.5, handlelength=2.1, handletextpad=0.45, fontsize=7.6)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968], h_pad=1.6, w_pad=1.45)

    letters = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
    col_xs = [min(axes[r, c].get_position().x0 for r in range(3)) - 0.046 for c in range(3)]
    for idx_p, letter in enumerate(letters):
        r, c = divmod(idx_p, 3)
        fy = axes[r, c].get_position().y1 + 0.012
        fig.text(col_xs[c], fy, letter, fontsize=11.0, fontweight="bold", color="#111111", va="bottom", ha="left")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"attribution_diagnostics.{ext}", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'attribution_diagnostics'}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
