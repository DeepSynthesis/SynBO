"""Build curated fANOVA variance summary table and figure across reaction classes.

Reads exact fANOVA results from benchmark/landscape/results/ and writes:
  - benchmark/landscape/results/fanova_generality.csv
  - benchmark/landscape/figures/fanova_generality.{png,svg}
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synbo_benchmark_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
LANDSCAPE_RES = BASE / "results"
OUT_RES = BASE / "results"
OUT_FIG = BASE / "figures"

INK = "#1A1A1A"
BLUE_1 = "#2B7EB8"
BLUE_2 = "#84BCDD"
BLUE_HI = "#E6EAF0"

RED_1 = "#C93B4E"
RED_2 = "#E4949F"
RED_HI = "#F5E2E5"

REF_1 = "#5E4FA2"
REF_2 = "#A396CE"
REF_HI = "#ECEAF4"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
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


def pick_row(df: pd.DataFrame, **conds) -> pd.Series:
    mask = np.ones(len(df), dtype=bool)
    for col, val in conds.items():
        mask &= df[col].astype(str).eq(str(val)).to_numpy()
    matched = df.loc[mask]
    if len(matched) != 1:
        raise ValueError(f"Expected 1 row for {conds}, got {len(matched)}")
    return matched.iloc[0]


def build_curated_table() -> pd.DataFrame:
    bartosz = pd.read_csv(LANDSCAPE_RES / "bartosz_low_order.csv")
    biginelli = pd.read_csv(LANDSCAPE_RES / "bartosz_biginelli_fanova.csv")
    liao = pd.read_csv(LANDSCAPE_RES / "liao_low_order.csv")
    diverse = pd.read_csv(LANDSCAPE_RES / "diverse_hte_low_order.csv")

    G_REF = "Pd-catalyzed cross-coupling HTE"
    G_METAL = "Cu-, Ni-, and Rh-catalyzed HTE"
    G_FREE = "Metal-free organic HTE"
    G_CONT = "Concentration–temperature HTE"

    # (group, display_label, df, match_dict, highlight_high_order, note)
    specs = [
        # 1. Main-text reference
        (G_REF, "B–H amination (yield)", bartosz,
         dict(response="B–H", scope="SynBO reference", scale="yield"), False, "Main-text Fig. 2"),
        (G_REF, "C–H arylation (yield)", bartosz,
         dict(response="CHA", scope="SynBO reference", scale="yield"), False, "Main-text Fig. 2"),
        (G_REF, "Suzuki–Miyaura (yield)", bartosz,
         dict(response="Suzuki", scope="SynBO reference", scale="yield"), False, "Main-text Fig. 2"),

        # 2. Non-Pd metal HTE
        (G_METAL, r"Rh hydrogenation (signed ee)$^{\mathrm{a}}$", diverse,
         dict(response="Rh asymmetric olefin hydrogenation", scope="main grid", scale="signed ee"), False,
         "Shared 2,304-cell main grid; conversion & signed ee"),
        (G_METAL, r"Rh hydrogenation (conversion)$^{\mathrm{a}}$", diverse,
         dict(response="Rh asymmetric olefin hydrogenation", scope="main grid", scale="conversion"), False,
         "Shared 2,304-cell main grid"),
        (G_METAL, "Ni asym. cross-coupling (UPLC P/IS)", liao,
         dict(response="Ni asymmetric cross-coupling", scope="Table S24 complete grid", scale="UPLC response ratio"), False,
         "Normalised P/IS gives 90.7%"),
        (G_METAL, "Ni aryl borylation (yield)", diverse,
         dict(response="Ni borylation", scope="matched alcohol solvent panels", scale="yield"), False,
         "Matched MeOH/EtOH panels"),
        (G_METAL, r"Cu fluorocyclopropanation, D–A (ee)$^{\mathrm{b}}$", liao,
         dict(response="Cu fluorocyclopropanation, donor–acceptor", scope="largest complete grid 1", scale="ee"), False,
         "Largest complete subgrid (864/959); full-table proj. 83.4%"),
        (G_METAL, r"Cu fluorocyclopropanation, acc. (ee)$^{\mathrm{b}}$", liao,
         dict(response="Cu fluorocyclopropanation, acceptor", scope="largest complete grid 1", scale="ee"), False,
         "Largest complete subgrid (504/951); full-table proj. 77.9%"),
        (G_METAL, r"Cu Chan–Lam (monoarylation yield)$^{\mathrm{c}}$", diverse,
         dict(response="Cu Chan–Lam sulfonamide coupling", scope="both acids, shared sulfonamides", scale="monoarylation yield"), False,
         "Shared 1,920-cell grid; replicate noise 1.9% of var"),
        (G_METAL, r"Cu Chan–Lam (bisarylation yield)$^{\mathrm{c}}$", diverse,
         dict(response="Cu Chan–Lam sulfonamide coupling", scope="both acids, shared sulfonamides", scale="bisarylation yield"), True,
         "Shared 1,920-cell grid; replicate noise 3.2% of var; ≥3rd = 44.0%"),

        # 3. Metal-free discrete-reagent HTE
        (G_FREE, "Alcohol deoxyfluorination (yield)", diverse,
         dict(response="Alcohol deoxyfluorination", scope="complete design", scale="yield"), False,
         "Capped at 100% gives 98.0%"),
        (G_FREE, r"Amide coupling, 5-factor (yield)$^{\mathrm{d}}$", liao,
         dict(response="Amide coupling", scope="2 × 4 × 2 recipes, largest substrate rectangle 1", scale="yield"), False,
         "5-factor separated (range across 5 blocks 85.9–90.7%; full 46,211 proj. 85.2%)"),
        (G_FREE, r"$\mathrm{S_NAr}$ heated plates (DESI-MS)$^{\mathrm{e}}$", diverse,
         dict(response="SNAr", scope="round 2 heated microtiter plates", scale="DESI-MS signal"), False,
         "log(1+counts) gives 78.0%; ion-count analytical signal"),

        # 4. Continuous hyperspaces
        (G_CONT, "SN1 14b (yield)", bartosz,
         dict(response="SN1 14b", scope="factorial core", scale="yield"), False,
         "Concentration scale gives 98.0%"),
        (G_CONT, "E1 13b (yield)", bartosz,
         dict(response="E1 13b", scope="factorial core", scale="yield"), False,
         "Concentration scale gives 95.5%"),
        (G_CONT, r"Hantzsch 19e (yield)$^{\mathrm{f}}$", bartosz,
         dict(response="Hantzsch 19e", scope="factorial core", scale="yield"), False,
         "Shared 54-cell nominal HPLC grid across 26 & 80 °C"),
        (G_CONT, r"Biginelli 1 (yield)$^{\mathrm{g}}$", biginelli,
         dict(response="Biginelli 1", scope="full HPLC grid", scale="yield"), False,
         "Shared 144-cell HPLC grid"),
        (G_CONT, r"Hantzsch 19d (yield)$^{\mathrm{f}}$", bartosz,
         dict(response="Hantzsch 19d", scope="factorial core", scale="yield"), False,
         "Shared 54-cell nominal HPLC grid"),
        (G_CONT, r"Hantzsch 19k (yield)$^{\mathrm{f}}$", bartosz,
         dict(response="Hantzsch 19k", scope="factorial core", scale="yield"), False,
         "Shared 54-cell nominal HPLC grid"),
        (G_CONT, r"SN1 15b (yield)$^{\mathrm{h}}$", bartosz,
         dict(response="SN1 15b", scope="factorial core", scale="yield"), False,
         "Shared 744-cell grid; conc. scale gives 95.2%"),
        (G_CONT, "Ugi 16e (yield)", bartosz,
         dict(response="Ugi 16e", scope="factorial core", scale="yield"), False,
         "Full 3,234-cell proj. 84.0% (grouped CV R²: 0.38→0.75)"),
        (G_CONT, r"Biginelli 2 (yield)$^{\mathrm{g}}$", biginelli,
         dict(response="Biginelli 2", scope="full HPLC grid", scale="yield"), False,
         "Shared 144-cell HPLC grid"),
        (G_CONT, r"Hantzsch 19j (yield)$^{\mathrm{f}}$", bartosz,
         dict(response="Hantzsch 19j", scope="factorial core", scale="yield"), False,
         "Shared 54-cell nominal HPLC grid"),
        (G_CONT, r"SN1 15d by-product (yield)$^{\mathrm{h}}$", bartosz,
         dict(response="SN1 15d", scope="factorial core", scale="yield"), True,
         "Shared 744-cell grid; conc. scale 67.8%; ≥3rd = 34.1%"),
        (G_CONT, r"Biginelli 8a by-product (yield)$^{\mathrm{g}}$", biginelli,
         dict(response="Biginelli 8a", scope="full HPLC grid", scale="yield"), True,
         "Shared 144-cell grid; conc. scale 71.7%; omitting lowest acid gives 69.7%"),
    ]

    records = []
    for group, label, df, conds, highlight, note in specs:
        r = pick_row(df, **conds)
        o1 = float(r["order_1"])
        o2 = float(r["order_2"])
        rem = float(r["remaining_variance"])
        le2 = float(r["order_le_2"])
        null = float(r["permuted_expected_le_2"])
        excess = 1.0 - (1.0 - le2) / (1.0 - null)
        records.append(dict(
            group=group,
            label=label,
            n=int(r["n"]),
            levels=str(r["levels"]),
            factors=str(r["factors"]),
            order_1_pct=o1 * 100.0,
            order_2_pct=o2 * 100.0,
            order_ge_3_pct=rem * 100.0,
            order_le_2_pct=le2 * 100.0,
            permuted_null_le_2_pct=null * 100.0,
            excess_low_order_pct=excess * 100.0,
            high_order_boundary=highlight,
            note=note,
        ))
    return pd.DataFrame(records)


def make_figure(table: pd.DataFrame) -> plt.Figure:
    configure_style()

    groups = [
        "Pd-catalyzed cross-coupling HTE",
        "Cu-, Ni-, and Rh-catalyzed HTE",
        "Metal-free organic HTE",
        "Concentration–temperature HTE",
    ]

    # Build y coordinates with clean group headers and gaps
    y_coords = []
    group_headers = []
    row_indices = []
    y = 0.0
    for g_idx, grp in enumerate(groups):
        if g_idx > 0:
            y += 0.65
        group_headers.append((y, grp))
        y += 0.78
        sub_idx = table.index[table["group"] == grp].tolist()
        for idx in sub_idx:
            y_coords.append(y)
            row_indices.append(idx)
            y += 0.92

    fig_h = max(6.8, 0.285 * y + 1.15)
    fig, ax = plt.subplots(figsize=(6.9, fig_h))
    fig.subplots_adjust(left=0.38, right=0.87, top=0.915, bottom=0.07)

    bar_h = 0.64
    for pos, idx in zip(y_coords, row_indices, strict=True):
        row = table.loc[idx]
        o1 = row["order_1_pct"]
        o2 = row["order_2_pct"]
        rem = row["order_ge_3_pct"]
        le2 = row["order_le_2_pct"]
        null = row["permuted_null_le_2_pct"]

        if row["group"] == "Pd-catalyzed cross-coupling HTE":
            c1, c2, c3 = REF_1, REF_2, REF_HI
            txt_c = REF_1
        elif row["high_order_boundary"]:
            c1, c2, c3 = RED_1, RED_2, RED_HI
            txt_c = RED_1
        else:
            c1, c2, c3 = BLUE_1, BLUE_2, BLUE_HI
            txt_c = "#1F2937"

        ax.barh(pos, o1, height=bar_h, left=0.0, facecolor=c1, edgecolor="white", linewidth=0.5, zorder=3)
        ax.barh(pos, o2, height=bar_h, left=o1, facecolor=c2, edgecolor="white", linewidth=0.5, zorder=3)
        ax.barh(pos, rem, height=bar_h, left=o1 + o2, facecolor=c3, edgecolor="white", linewidth=0.5, zorder=3)

        # Permutation null marker
        ax.scatter(
            null, pos, s=22, marker="o",
            facecolor="white", edgecolor="#1E293B", linewidth=0.9, zorder=5,
        )

        # Right-side exact <=2nd percentage
        ax.text(
            101.8, pos, f"{le2:4.1f}%",
            va="center", ha="left", fontsize=7.0,
            fontweight="bold" if (row["high_order_boundary"] or row["group"] == "Pd-catalyzed cross-coupling HTE") else "normal",
            color=txt_c,
        )

    # Group headers and subtle divider rules
    for g_idx, (hy, gname) in enumerate(group_headers):
        if g_idx > 0:
            ax.axhline(hy - 0.36, color="#DCE2E8", linewidth=0.65, zorder=1)
        ax.text(
            -2.0, hy + 0.08, gname,
            va="center", ha="right", fontsize=7.6, fontweight="bold", color="#334155",
            clip_on=False,
        )

    ax.set_yticks(y_coords)
    ax.set_yticklabels([table.loc[idx, "label"] for idx in row_indices])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of measured response variance (%)", labelpad=4)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E8ECEF", linewidth=0.55, zorder=0)

    # Right column header
    ax.text(101.8, -0.35, "≤2nd", va="bottom", ha="left", fontsize=7.2, fontweight="bold", color="#334155")

    # Legend across top (symmetric 3x2 grid)
    handles = [
        Patch(facecolor=BLUE_1, edgecolor="none", label="1st order"),
        Patch(facecolor=BLUE_2, edgecolor="none", label="2nd order"),
        Patch(facecolor=BLUE_HI, edgecolor="#CBD5E1", linewidth=0.5, label="Orders ≥3"),
        Patch(facecolor=REF_1, edgecolor="none", label="Pd cross-coupling HTE"),
        Patch(facecolor=RED_1, edgecolor="none", label="High-order boundary (≥3rd > 30%)"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.8,
               markerfacecolor="white", markeredgecolor="#1E293B", markeredgewidth=0.9,
               label="Permutation null (≤2nd)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.1,
        handletextpad=0.45,
    )
    return fig


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    table = build_curated_table()
    csv_path = OUT_RES / "fanova_generality.csv"
    out_csv = table.copy()
    for c in ("order_1_pct", "order_2_pct", "order_ge_3_pct", "order_le_2_pct",
              "permuted_null_le_2_pct", "excess_low_order_pct"):
        out_csv[c] = out_csv[c].round(2)
    out_csv.to_csv(csv_path, index=False)
    print(f"Saved {csv_path} ({len(table)} rows)")

    fig = make_figure(table)
    stem = OUT_FIG / "fanova_generality"
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


if __name__ == "__main__":
    main()
