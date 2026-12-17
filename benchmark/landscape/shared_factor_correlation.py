"""Subset-averaged intraclass yield correlation vs. number of fixed shared reaction factors."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
HTE_DIR = BASE_DIR.parent / "datasets"
OUTPUT_STEM = BASE_DIR / "figures" / "shared_factor_correlation"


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

LINE_COLORS = ("#5E4FA2", "#3288BD", "#D53E4F")
MARKERS = ("o", "s", "^")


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


def compute_shared_factor_correlation() -> list[dict]:
    """Compute subset-averaged intraclass yield correlation vs. number of fixed shared factors k.

    For k >= 1 and each k-factor subset S, reactions are grouped by identical levels on S while the
    remaining d - k factors vary freely (and may coincidentally match); standardized covariance is
    computed over all distinct pairs within each group and averaged equally across all C(d, k)
    subsets. For k = 0 (no factor held fixed), all distinct pairs across the full grid give
    -1 / (n - 1), matching the exact expected permuted null.
    """
    results = []
    for spec in DATASETS:
        df = pd.read_csv(HTE_DIR / spec.relative_path)
        y = df[spec.target].to_numpy(dtype=np.float64)
        n = len(y)
        d = len(spec.factors)
        mu = float(np.mean(y))
        var = float(np.mean((y - mu) ** 2))
        yc = y - mu

        # k = 0 (no factor fixed; all distinct pairs) = exact expected permuted null
        r_means = [-1.0 / (n - 1)]
        for k in range(1, d):
            subset_rs = []
            for subset in combinations(spec.factors, k):
                by_arg = subset[0] if k == 1 else list(subset)
                sum_prod = 0.0
                tot_pairs = 0
                for _, idx in df.groupby(by_arg, sort=False, observed=True).groups.items():
                    idx_arr = np.asarray(idx, dtype=int)
                    m = len(idx_arr)
                    if m < 2:
                        continue
                    vc = yc[idx_arr]
                    sum_prod += 0.5 * (float(vc.sum()) ** 2 - float(np.sum(vc**2)))
                    tot_pairs += m * (m - 1) // 2
                subset_rs.append((sum_prod / tot_pairs) / var)
            r_means.append(float(np.mean(subset_rs)))

        results.append(
            {
                "spec": spec,
                "d": d,
                "k": np.arange(d, dtype=int),
                "r_mean": np.asarray(r_means, dtype=float),
            }
        )
    return results


def make_figure() -> plt.Figure:
    configure_style()
    results = compute_shared_factor_correlation()

    fig, ax = plt.subplots(figsize=(4.35, 3.25))
    ax.axhline(
        0.0,
        color="#6E6E6E",
        linewidth=1.05,
        linestyle=(0, (4, 2.5)),
        zorder=2,
    )

    for idx, res in enumerate(results):
        color = LINE_COLORS[idx]
        marker = MARKERS[idx]
        label = f"{res['spec'].name} ({res['d']} factors)"
        ax.plot(
            res["k"],
            res["r_mean"],
            color=color,
            linewidth=1.85,
            marker=marker,
            markersize=5.4,
            markerfacecolor="white",
            markeredgewidth=1.55,
            markeredgecolor=color,
            label=label,
            zorder=4,
        )

    ax.set_xlim(-0.22, 4.22)
    ax.set_ylim(-0.04, 0.68)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax.set_xlabel("Number of shared reaction factors")
    ax.set_ylabel("Pairwise yield correlation (r)")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, _ = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            color="#6E6E6E",
            linewidth=1.05,
            linestyle=(0, (4, 2.5)),
            label="Permuted null",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        handlelength=2.0,
        handletextpad=0.55,
        labelspacing=0.40,
    )
    fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.17)
    return fig


def main() -> None:
    fig = make_figure()
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {OUTPUT_STEM.with_suffix('.png')} and {OUTPUT_STEM.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
