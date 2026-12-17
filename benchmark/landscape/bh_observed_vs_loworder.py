"""Observed B-H yield landscape vs. 1st + 2nd-order fANOVA reconstruction."""

from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "datasets" / "B-H_HTE" / "B-H_HTE.csv"
OUTPUT_STEM = BASE_DIR / "figures" / "bh_observed_vs_loworder"

FACTORS = ("aryl_halide", "additive", "base", "ligand")
TARGET = "yield"

BASE_NAMES = {
    "CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC": "P2Et",
    "CN(C)/C(N(C)C)=N\\C(C)(C)C": "BTMG",
    "CN1CCCN2CCCN=C12": "MTBD",
}

LIGAND_NAMES = {
    "CC(C)C1=CC(C(C)C)=CC(C(C)C)=C1C2=C(P(C3CCCCC3)C4CCCCC4)C=CC=C2": "XPhos",
    "CC(C)C(C=C(C(C)C)C=C1C(C)C)=C1C2=CC=CC=C2P(C(C)(C)C)C(C)(C)C": "tBuXPhos",
    "CC(C)C1=CC(C(C)C)=CC(C(C)C)=C1C2=C(P(C(C)(C)C)C(C)(C)C)C(OC)=CC=C2OC": "tBuBrettPhos",
    "CC(C1=C(C2=C(OC)C=CC(OC)=C2P(C34CC5CC(C4)CC(C5)C3)C67CC8CC(C7)CC(C8)C6)C(C(C)C)=CC(C(C)C)=C1)C": "AdBrettPhos",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def exact_fanova_projection(
    dataframe: pd.DataFrame,
    factors: tuple[str, ...],
    target: str,
    maximum_order: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact order-limited fANOVA projection and residual on a complete grid."""
    response = dataframe[target].to_numpy(dtype=float)
    grand_mean = float(np.mean(response))
    projection = np.full(len(dataframe), grand_mean, dtype=float)
    components: dict[tuple[str, ...], pd.DataFrame] = {}

    for order in range(1, maximum_order + 1):
        for subset in combinations(factors, order):
            component = (
                dataframe.groupby(list(subset), sort=False, observed=True)[target]
                .mean()
                .reset_index(name="effect")
            )
            component["effect"] -= grand_mean

            for lower_order in range(1, order):
                for lower_subset in combinations(subset, lower_order):
                    component = component.merge(
                        components[lower_subset],
                        on=list(lower_subset),
                        how="left",
                        validate="many_to_one",
                    )
                    component["effect"] -= component.pop("lower_effect")

            components[subset] = component.rename(columns={"effect": "lower_effect"})
            aligned = dataframe[list(subset)].merge(
                components[subset],
                on=list(subset),
                how="left",
                validate="many_to_one",
            )
            projection += aligned["lower_effect"].to_numpy(dtype=float)

    return projection, response - projection


def prepare_bh_matrices() -> dict:
    df = pd.read_csv(DATA_PATH)
    proj2, res2 = exact_fanova_projection(df, FACTORS, TARGET, maximum_order=2)
    y = df[TARGET].to_numpy(dtype=float)
    r2 = float(1.0 - np.var(res2) / np.var(y))

    df["recon2"] = proj2

    base_order = list(pd.unique(df["base"]))
    halide_order = list(pd.unique(df["aryl_halide"]))
    ligand_order = list(pd.unique(df["ligand"]))
    additive_order = list(pd.unique(df["additive"]))

    row_index = pd.MultiIndex.from_product([base_order, halide_order], names=["base", "aryl_halide"])
    col_index = pd.MultiIndex.from_product([ligand_order, additive_order], names=["ligand", "additive"])

    obs_mat = (
        df.pivot(index=["base", "aryl_halide"], columns=["ligand", "additive"], values=TARGET)
        .reindex(index=row_index, columns=col_index)
        .to_numpy(dtype=float)
    )
    recon_mat = (
        df.pivot(index=["base", "aryl_halide"], columns=["ligand", "additive"], values="recon2")
        .reindex(index=row_index, columns=col_index)
        .to_numpy(dtype=float)
    )

    return {
        "obs": obs_mat,
        "recon": recon_mat,
        "r2": r2,
        "base_labels": [BASE_NAMES[b] for b in base_order],
        "ligand_labels": [LIGAND_NAMES[l] for l in ligand_order],
        "n_halides": len(halide_order),
        "n_additives": len(additive_order),
    }


def draw_bh_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    title: str,
    base_labels: list[str],
    ligand_labels: list[str],
    n_halides: int,
    n_additives: int,
    *,
    show_ylabel: bool = True,
):
    im = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        aspect="auto",
        interpolation="nearest",
    )

    for b_idx in range(1, len(base_labels)):
        ax.axhline(b_idx * n_halides - 0.5, color="#4A4A4A", linewidth=0.75, alpha=0.75)
    for l_idx in range(1, len(ligand_labels)):
        ax.axvline(l_idx * n_additives - 0.5, color="#4A4A4A", linewidth=0.75, alpha=0.75)

    ligand_centers = [(i + 0.5) * n_additives - 0.5 for i in range(len(ligand_labels))]
    ax.set_xticks(ligand_centers)
    ax.set_xticklabels(ligand_labels, fontsize=7.6)
    ax.tick_params(axis="x", length=0, pad=3.5)

    base_centers = [(i + 0.5) * n_halides - 0.5 for i in range(len(base_labels))]
    ax.set_yticks(base_centers)
    if show_ylabel:
        ax.set_yticklabels(base_labels, fontsize=7.8)
        ax.set_ylabel("Bases (3) × Aryl halides (15)", fontsize=8.5, labelpad=4)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=3.5)

    ax.set_xlabel("Ligands (4) × Additives (22)", fontsize=8.5, labelpad=4)
    ax.set_title(title, fontsize=8.8, pad=6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#333333")

    return im


def make_figure() -> plt.Figure:
    configure_style()
    bh = prepare_bh_matrices()

    fig = plt.figure(figsize=(8.6, 2.75))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.032], wspace=0.08, figure=fig)
    ax_obs = fig.add_subplot(gs[0, 0])
    ax_rec = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    im = draw_bh_heatmap(
        ax_obs,
        bh["obs"],
        "Observed B–H yield landscape",
        bh["base_labels"],
        bh["ligand_labels"],
        bh["n_halides"],
        bh["n_additives"],
        show_ylabel=True,
    )
    draw_bh_heatmap(
        ax_rec,
        bh["recon"],
        f"1st + 2nd-order reconstruction ($R^2$ = {bh['r2']*100:.1f}%)",
        bh["base_labels"],
        bh["ligand_labels"],
        bh["n_halides"],
        bh["n_additives"],
        show_ylabel=False,
    )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Yield (%)", fontsize=8.5, labelpad=4)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.ax.tick_params(labelsize=7.8, width=0.65, length=2.5)
    cbar.outline.set_linewidth(0.7)

    fig.subplots_adjust(left=0.075, right=0.935, top=0.89, bottom=0.18)
    return fig


def main() -> None:
    fig = make_figure()
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {OUTPUT_STEM.with_suffix('.png')} and {OUTPUT_STEM.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
