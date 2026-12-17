"""Generate publication-grade 5-panel Fig. 5 for SynBO post-hoc importance attribution.

Panels (all 100% real experimental data, zero ML imputation, zero 95% CIs):
  a: C-N coupling (29,572 real reactions): 6-factor empirical Sobol total-effect profile (n=100)
  b: C-N coupling (29,572 real reactions): 6-factor Spearman rho learning curves (n=20..100)
  c: C-N coupling (29,572 real reactions): Split-triangle 2x2 non-additivity matrix (5.15M real rects)
  d: CHA (1,728 real reactions): Complete-factorial 5-factor Spearman rho learning curves (n=10..80)
  e: CHA dual-objective contrast (same 40 BO reactions): Interactive yield vs additive cost + temp control

Saves benchmark/interpretability/figures/attribution_overview.{pdf,png,svg}.
"""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo-matplotlib")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmark/interpretability/results"
OUT_FIG = ROOT / "benchmark/interpretability/figures"

# Cohesive Nature-style colorblind-safe palette
C_SYNBO = "#1B6CA8"     # Deep ocean blue (SynBO HCGP)
C_STD = "#D95F02"       # Warm vermilion (SynBO-std)
C_RF = "#7570B3"        # Muted violet (RF)
C_RAND = "#66A61E"      # Olive green (Random)
C_OFAT = "#8C8C8C"      # Neutral slate grey (OFAT)
C_REF = "#1A1A1A"       # Charcoal black (Ground-truth reference)
C_COST = "#009E73"      # Teal (CHA Cost)
C_UNC = "#E76F51"       # Coral (Epistemic uncertainty)

CN_LABELS = {
    "base": "Base",
    "temperature": "Temp.",
    "ligand": "Ligand",
    "catalyst": "Catalyst",
    "electro": "Electro.",
    "solvent": "Solvent",
}


def set_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_title(ax, letter: str, title: str, x_letter: float = -0.17):
    ax.text(x_letter, 1.10, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="top", ha="left")
    ax.set_title(title, pad=8, fontweight="semibold", fontsize=8.5)


def draw_panel_a(ax):
    """C-N 29k: 6-factor total-effect profile at n=100 (Reference vs SynBO HCGP vs RF)."""
    ref = pd.read_csv(RES / "cn_29k/reference_factors.csv").sort_values("norm_importance", ascending=False)
    runs = pd.read_csv(RES / "cn_29k/runs_factors.csv.gz")
    runs_100 = runs[runs["n"] == 100]
    prof = pd.read_csv(RES / "cn_29k/factor_profiles.csv")
    prof_100 = prof[prof["n"] == 100]

    order = ref["factor"].tolist()
    x = np.arange(len(order))
    ref_vals = ref.set_index("factor").loc[order, "norm_importance"].to_numpy()
    hc_mean = prof_100[prof_100["method"] == "SynBO_HCGP"].set_index("factor").loc[order, "mean"].to_numpy()
    rf_mean = prof_100[prof_100["method"] == "RF"].set_index("factor").loc[order, "mean"].to_numpy()

    w = 0.30
    ax.bar(x - w / 2, hc_mean, width=w, color=C_SYNBO, alpha=0.88, edgecolor="white", linewidth=0.5, label="SynBO (HCGP)", zorder=2)
    ax.bar(x + w / 2, rf_mean, width=w, color=C_RF, alpha=0.68, edgecolor="white", linewidth=0.5, label="RF (BO data)", zorder=2)

    rng = np.random.default_rng(42)
    hc_runs = runs_100[runs_100["method"] == "SynBO_HCGP"]
    for i, f in enumerate(order):
        vals = hc_runs[hc_runs["factor"] == f]["score"].to_numpy()
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(np.full_like(vals, i - w / 2) + jitter, vals, s=7.0, color="#0D3B66", alpha=0.25, linewidths=0, zorder=3)

    ax.scatter(x, ref_vals, marker="D", s=30, color=C_REF, edgecolor="white", linewidth=0.65, label="Real ref. (29,572)", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([CN_LABELS[f] for f in order], rotation=22, ha="right")
    ax.set_ylabel("Normalized total-effect share")
    ax.set_ylim(0, 0.48)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, handletextpad=0.45, borderpad=0.1)
    panel_title(ax, "a", "C–N factor profile (n = 100)", x_letter=-0.20)


def draw_panel_b(ax):
    """C-N 29k: 6-factor Spearman rho across budgets n=20..100."""
    df = pd.read_csv(RES / "cn_29k/summary.csv")
    specs = [
        ("SynBO_HCGP", "SynBO (HCGP)", C_SYNBO, "-", "o", 2.1, 4.8, 5),
        ("SynBO_std", "SynBO (std)", C_STD, "--", "s", 1.4, 3.8, 4),
        ("RF", "RF (BO data)", C_RF, ":", "^", 1.45, 4.1, 3),
        ("Random_HCGP", "Random (HCGP)", C_RAND, "-.", "D", 1.35, 3.5, 3),
        ("OFAT_HCGP", "OFAT (HCGP)", C_OFAT, "--", "v", 1.35, 3.7, 2),
    ]
    for mkey, lbl, col, ls, mk, lw, ms, z in specs:
        sub = df[df["method"] == mkey].sort_values("n")
        ax.plot(sub["n"], sub["factor_rho_mean"], linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=ms, label=lbl, zorder=z)

    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_xlim(15, 105)
    ax.set_ylim(0.12, 0.75)
    ax.set_xlabel("Experiments (n)")
    ax.set_ylabel("6-factor Spearman ρ")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", ncol=1, handlelength=1.65, labelspacing=0.25)
    panel_title(ax, "b", "C–N factor recovery (50 seeds)", x_letter=-0.20)


def draw_panel_c(ax):
    """C-N 29k: Split-triangle 2x2 non-additivity matrix (Upper: Real ref; Lower: SynBO HCGP n=100)."""
    ref_p = pd.read_csv(RES / "cn_29k/reference_pairs.csv")
    est_p = pd.read_csv(RES / "cn_29k/pair_profiles.csv")
    est_100 = est_p[(est_p["n"] == 100) & (est_p["method"] == "SynBO_HCGP")]

    order = ["base", "temperature", "ligand", "catalyst", "solvent", "electro"]
    k = len(order)

    ref_lookup = {}
    for _, r in ref_p.iterrows():
        a, b = r["factor_1"], r["factor_2"]
        ref_lookup[(a, b)] = r["norm_importance"]
        ref_lookup[(b, a)] = r["norm_importance"]

    est_lookup = {}
    for _, r in est_100.iterrows():
        a, b = r["pair"].split("|")
        est_lookup[(a, b)] = r["mean"]
        est_lookup[(b, a)] = r["mean"]

    mat = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            fi, fj = order[i], order[j]
            mat[i, j] = ref_lookup.get((fi, fj), np.nan) if i < j else est_lookup.get((fi, fj), np.nan)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#EFEFEF")
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=0.20, aspect="equal")

    for i in range(k):
        for j in range(k):
            if i == j:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#E6EBF0", edgecolor="white", linewidth=0.8))
            else:
                val = mat[i, j]
                if np.isnan(val):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#F5F5F5", hatch="////", edgecolor="#BBBBBB", linewidth=0.5))
                    ax.text(j, i, "n.m.", ha="center", va="center", fontsize=6.2, color="#666666", style="italic")
                else:
                    txt_col = "white" if val >= 0.11 else "#1A1A1A"
                    is_top = (i == 0 and j == 1) or (i == 1 and j == 0)
                    ax.text(j, i, f"{val*100:.1f}", ha="center", va="center", fontsize=6.4, color=txt_col,
                            fontweight="bold" if is_top else "normal")

    ax.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color="#333333", linewidth=0.85)
    labels = [CN_LABELS[f] for f in order]
    ax.set_xticks(np.arange(k))
    ax.set_yticks(np.arange(k))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.0)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.tick_params(length=2.2)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
        sp.set_color("#555555")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20])
    cbar.set_ticklabels(["0", "5", "10", "15", "20%"])
    cbar.ax.tick_params(labelsize=6.6, length=2.2)

    panel_title(ax, "c", "C–N 2×2 pairs (%): Ref (↗) / SynBO (↙)", x_letter=-0.26)


def draw_panel_d(ax):
    """CHA (1,728 real): Factor Spearman rho learning curves across n=10..80 (50 paired seeds)."""
    df = pd.read_csv(RES / "cha/summary.csv")
    specs = [
        ("SynBO_HCGP", "SynBO (HCGP)", C_SYNBO, "-", "o", 2.1, 4.8, 5),
        ("SynBO_std", "SynBO (std)", C_STD, "--", "s", 1.4, 3.8, 4),
        ("RF", "RF (BO data)", C_RF, ":", "^", 1.45, 4.1, 3),
        ("Random_HCGP", "Random (HCGP)", C_RAND, "-.", "D", 1.35, 3.5, 3),
        ("OFAT_HCGP", "OFAT (HCGP)", C_OFAT, "--", "v", 1.35, 3.7, 2),
    ]
    for mkey, lbl, col, ls, mk, lw, ms, z in specs:
        sub = df[df["method"] == mkey].sort_values("n")
        ax.plot(sub["n"], sub["marg_rho_mean"], linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=ms, label=lbl, zorder=z)

    ax.set_xticks([10, 20, 40, 60, 80])
    ax.set_xlim(6, 84)
    ax.set_ylim(0.15, 1.00)
    ax.set_xlabel("Experiments (n)")
    ax.set_ylabel("5-factor Spearman ρ")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", handlelength=1.65, labelspacing=0.25)
    panel_title(ax, "d", "CHA factor recovery (50 seeds)", x_letter=-0.20)


def draw_panel_e(ax):
    """CHA dual-objective contrast at n=40: Interactive Yield vs Additive Cost + Temp negative control."""
    dual = pd.read_csv(RES / "cha/dual_objective_summary.csv")
    row40 = dual[dual["n"] == 40].iloc[0]
    ref_y = pd.read_csv(RES / "cha/reference_yield.csv")
    ref_c = pd.read_csv(RES / "cha/reference_cost.csv")

    cats = ["Ligand", "Solvent", "Base", "Temp.", "Conc.", "2nd-order"]
    y_est = [row40["yield_ligand"], row40["yield_solvent"], row40["yield_base"], row40["yield_temp"], row40["yield_conc"], row40["yield_o2_share"]]
    c_est = [row40["cost_ligand"], row40["cost_solvent"], row40["cost_base"], row40["cost_temp"], row40["cost_conc"], row40["cost_o2_share"]]

    def get_ref(df_r):
        o1 = df_r[df_r["order"] == 1].set_index("term")["var_fraction_12"]
        o2_sum = float(df_r[df_r["order"] == 2]["var_fraction_12"].sum())
        return [o1["ligand"], o1["solvent"], o1["base"], o1["temperature"], o1["concentration"], o2_sum]

    y_ref = get_ref(ref_y)
    c_ref = get_ref(ref_c)

    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, y_est, width=w, color=C_SYNBO, alpha=0.88, edgecolor="white", linewidth=0.5, label=f"Yield (α₂ = {row40['yield_alpha2']:.2f})", zorder=2)
    ax.bar(x + w / 2, c_est, width=w, color=C_COST, alpha=0.85, edgecolor="white", linewidth=0.5, label=f"Cost  (α₂ = {row40['cost_alpha2']:.2f})", zorder=2)

    ax.scatter(x - w / 2, y_ref, marker="D", s=24, color=C_REF, edgecolor="white", linewidth=0.55, zorder=5, label="Exact ref.")
    ax.scatter(x + w / 2, c_ref, marker="D", s=24, color=C_REF, edgecolor="white", linewidth=0.55, zorder=5)

    ax.axvline(4.5, color="#AAAAAA", linestyle="--", linewidth=0.75)

    ax.annotate("0.03%", xy=(3 + w / 2, 0.015), xytext=(3 + w / 2 + 0.15, 0.19),
                ha="center", fontsize=6.8, fontweight="bold", color=C_COST,
                arrowprops=dict(arrowstyle="->", color=C_COST, lw=0.85, shrinkA=1, shrinkB=2))

    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=22, ha="right", fontsize=7.2)
    ax.set_ylabel("Variance share (orders 1–2)")
    ax.set_ylim(0, 0.96)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.55, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.56, 0.99), handlelength=1.15, labelspacing=0.25)
    panel_title(ax, "e", "CHA yield vs cost (same n = 40)", x_letter=-0.20)


def main():
    set_style()
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.75), dpi=300)
    plt.subplots_adjust(left=0.068, right=0.975, top=0.91, bottom=0.10, wspace=0.40, hspace=0.46)

    draw_panel_a(axes[0, 0])
    draw_panel_b(axes[0, 1])
    draw_panel_c(axes[0, 2])
    draw_panel_d(axes[1, 0])
    draw_panel_e(axes[1, 1])
    axes[1, 2].axis("off")

    pdf_path = OUT_FIG / "attribution_overview.pdf"
    png_path = OUT_FIG / "attribution_overview.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
