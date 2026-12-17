"""Exact fANOVA response variance hierarchy across complete factorial HTE datasets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
HTE_DIR = BASE_DIR.parent / "datasets"
OUTPUT_STEM = BASE_DIR / "figures" / "fanova_variance"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    relative_path: str
    factors: tuple[str, ...]
    target: str


DATASETS = (
    DatasetSpec("B–H", "B-H_HTE/B-H_HTE.csv", ("aryl_halide", "additive", "base", "ligand"), "yield"),
    DatasetSpec("Suzuki", "suzuki_HTE/suzuki_HTE.csv", ("solvent", "ligand", "reactant1", "reactant2", "base"), "mp_yield"),
    DatasetSpec("CHA", "CHA_HTE/CHA_HTE.csv", ("concentration", "temperature", "base", "ligand", "solvent"), "yield"),
)

ORDER_LABELS = ("1st", "2nd", "3rd", "Higher")
DATASET_ORDER_COLORS = {
    "B–H": ("#5E4FA2", "#8577B8", "#AFA5CF", "#D9D1EC"),
    "Suzuki": ("#3288BD", "#69A7CC", "#99C3DC", "#C8DDEC"),
    "CHA": ("#D53E4F", "#DF7883", "#E8A1AA", "#F1C4C9"),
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


def functional_anova_order_shares(
    dataframe: pd.DataFrame,
    factors: tuple[str, ...],
    target: str,
) -> np.ndarray:
    """Return exact orthogonal fANOVA variance shares by interaction order."""
    response = dataframe[target].to_numpy(dtype=float)
    grand_mean = float(np.mean(response))
    total_variance = float(np.mean((response - grand_mean) ** 2))
    if total_variance <= 0:
        return np.zeros(len(factors), dtype=float)

    components: dict[tuple[str, ...], pd.DataFrame] = {}
    shares = np.zeros(len(factors), dtype=float)

    for order in range(1, len(factors) + 1):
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

            values = component["effect"].to_numpy(dtype=float)
            shares[order - 1] += float(np.mean(values**2)) / total_variance
            components[subset] = component.rename(columns={"effect": "lower_effect"})

    shares /= shares.sum()
    return shares


def random_null_order_shares(level_counts: list[int]) -> np.ndarray:
    """Expected fANOVA variance shares for a randomly permuted grid."""
    total_degrees = int(np.prod(level_counts)) - 1
    shares = np.zeros(len(level_counts), dtype=float)
    for order in range(1, len(level_counts) + 1):
        degrees = sum(
            int(np.prod([level_counts[idx] - 1 for idx in subset]))
            for subset in combinations(range(len(level_counts)), order)
        )
        shares[order - 1] = degrees / total_degrees
    return shares


def collapse_anova_orders(shares: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            float(shares[0]),
            float(shares[1]) if len(shares) > 1 else 0.0,
            float(shares[2]) if len(shares) > 2 else 0.0,
            float(shares[3:].sum()) if len(shares) > 3 else 0.0,
        ]
    )


def make_figure() -> plt.Figure:
    configure_style()
    analyses = []
    for spec in DATASETS:
        df = pd.read_csv(HTE_DIR / spec.relative_path)
        level_counts = [int(df[factor].nunique()) for factor in spec.factors]
        analyses.append(
            (
                spec,
                collapse_anova_orders(functional_anova_order_shares(df, spec.factors, spec.target)),
                collapse_anova_orders(random_null_order_shares(level_counts)),
            )
        )

    fig, ax = plt.subplots(figsize=(4.65, 3.25))
    x_positions = np.arange(len(analyses), dtype=float)
    observed_width = 0.44
    null_width = 0.24

    for x_pos, (spec, observed, null) in zip(x_positions, analyses, strict=True):
        obs_bottom = 0.0
        null_bottom = 0.0
        order_colors = DATASET_ORDER_COLORS[spec.name]
        for order_idx in range(4):
            ax.bar(
                x_pos - 0.12,
                observed[order_idx] * 100.0,
                width=observed_width,
                bottom=obs_bottom,
                facecolor=order_colors[order_idx],
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            ax.bar(
                x_pos + 0.25,
                null[order_idx] * 100.0,
                width=null_width,
                bottom=null_bottom,
                facecolor=order_colors[order_idx],
                edgecolor="#5F5F5F",
                linewidth=0.55,
                hatch="////",
                zorder=3,
            )
            obs_bottom += observed[order_idx] * 100.0
            null_bottom += null[order_idx] * 100.0

        top_12 = (observed[0] + observed[1]) * 100.0
        ax.text(
            x_pos - 0.12,
            102.0,
            f"≤2nd: {top_12:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#333333",
        )

    ax.set_xlim(-0.56, len(analyses) - 0.36)
    ax.set_ylim(0.0, 111.0)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([spec.name for spec, _, _ in analyses])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Response variance (%)")
    ax.set_xlabel("Complete factorial HTE dataset")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    order_legend_colors = ("#4D4D4D", "#858585", "#B8B8B8", "#E2E2E2")
    order_handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for color, label in zip(order_legend_colors, ORDER_LABELS, strict=True)
    ]
    style_handles = [
        Patch(facecolor="#5F5F5F", edgecolor="#5F5F5F", label="Observed"),
        Patch(facecolor="#EEEEEE", edgecolor="#5F5F5F", hatch="////", label="Permuted"),
    ]
    leg1 = ax.legend(
        handles=order_handles,
        title="Order",
        title_fontsize=7.4,
        loc="upper left",
        bbox_to_anchor=(1.01, 0.98),
        frameon=False,
        handlelength=1.1,
        handletextpad=0.45,
        labelspacing=0.35,
    )
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)
    ax.legend(
        handles=style_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 0.45),
        frameon=False,
        handlelength=1.1,
        handletextpad=0.45,
        labelspacing=0.35,
    )
    fig.subplots_adjust(left=0.14, right=0.78, top=0.95, bottom=0.17)
    return fig


def main() -> None:
    fig = make_figure()
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {OUTPUT_STEM.with_suffix('.png')} and {OUTPUT_STEM.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
