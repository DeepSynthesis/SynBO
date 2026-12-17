"""Interaction-order analysis of the observed Robowski hyperspace data."""

from __future__ import annotations

import argparse
from itertools import combinations
from math import prod
from pathlib import Path

from fanova_variance import (
    DATASETS,
    HTE_DIR,
    functional_anova_order_shares,
    random_null_order_shares,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from sklearn.model_selection import KFold


OUT = Path(__file__).resolve().parent


def result(name, scope, scale, method, frame, factors, target, shares, null, **extra):
    return dict(
        response=name,
        scope=scope,
        scale=scale,
        method=method,
        n=len(frame),
        factors=" | ".join(factors),
        levels=" × ".join(str(frame[c].nunique()) for c in factors),
        source_column=target,
        order_1=shares[0],
        order_2=shares[1],
        remaining_variance=shares[2:].sum(),
        order_le_2=shares[:2].sum(),
        permuted_expected_le_2=null,
        **extra,
    )


def exact(frame, factors, targets, scope="factorial core"):
    levels = [frame[c].nunique() for c in factors]
    if frame[list(factors)].isna().any().any():
        raise ValueError(f"Missing factor values for {targets}")
    if frame.duplicated(list(factors)).any() or len(frame) != prod(levels):
        raise ValueError(f"Expected a complete grid for {targets}, got {len(frame)} rows, {levels}")
    null = random_null_order_shares(levels)[:2].sum()
    for name, target, scale in targets:
        y = frame[target].to_numpy(float)
        if not np.isfinite(y).all():
            raise ValueError(f"{name}: non-finite response")
        if np.ptp(y) == 0:
            yield result(name, scope, scale, "constant", frame, factors, target, np.full(3, np.nan), np.nan)
            continue
        shares = functional_anova_order_shares(frame, factors, target)
        yield result(name, scope, scale, "exact fANOVA", frame, factors, target, shares, null)


def indicator_blocks(frame, factors):
    """Generate nested spaces spanning arbitrary functions of one or two factors."""
    blocks = [np.ones((len(frame), 1))]
    for order in (1, 2):
        for subset in combinations(factors, order):
            codes, levels = pd.factorize(pd.MultiIndex.from_frame(frame[list(subset)]))
            blocks.append(np.eye(len(levels))[codes])
        yield np.column_stack(blocks)


def projected(frame, factors, targets, group_columns):
    """Fit nested spaces under equal weights on observed conditions."""
    main, pair = indicator_blocks(frame, factors)
    y = frame[[target for _, target, _ in targets]].to_numpy(float)
    if not np.isfinite(y).all() or frame[list(factors)].isna().any().any():
        raise ValueError("Projection requires observed factor levels and finite responses")
    total = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    if np.any(total == 0):
        raise ValueError("Projection requires a varying response")

    cumulative = []
    ranks = []
    for design in (main, pair):
        coefficients, _, rank, _ = lstsq(design, y, cond=1e-10)
        cumulative.append(1 - ((y - design @ coefficients) ** 2).sum(axis=0) / total)
        ranks.append(rank - 1)  # The intercept does not explain centered variance.

    group_ids, unique_groups = pd.factorize(pd.MultiIndex.from_frame(frame[list(group_columns)]))
    cv_error = np.zeros((2, y.shape[1]))
    cv_baseline = np.zeros(y.shape[1])
    splits = KFold(n_splits=5, shuffle=True, random_state=42)
    for _, held_out in splits.split(unique_groups):
        test = np.isin(group_ids, held_out)
        train = ~test
        cv_baseline += ((y[test] - y[train].mean(axis=0)) ** 2).sum(axis=0)
        for i, design in enumerate((main, pair)):
            coefficients, _, _, _ = lstsq(design[train], y[train], cond=1e-10)
            cv_error[i] += ((y[test] - design[test] @ coefficients) ** 2).sum(axis=0)
    cv = 1 - cv_error / cv_baseline

    for i, (name, target, scale) in enumerate(targets):
        r1, r2 = (r[i] for r in cumulative)
        yield result(
            name, "all observed", scale, "nested projection", frame, factors, target,
            np.array([r1, r2 - r1, 1 - r2]), ranks[1] / (len(frame) - 1),
            main_df=ranks[0], pairwise_cumulative_df=ranks[1],
            grouped_cv_r2_main=cv[0, i], grouped_cv_r2_le_2=cv[1, i],
        )


def hantzsch(data):
    factors = (
        "c#methoxybenzaldehyde_[M]", "c#ethyl_acetoacetate_[M]", "c#ammonium_acetate_[M]",
    )
    nominal = ([0.011, 0.056, 0.100], [0.011, 0.056, 0.100], [0.105, 0.255, 0.400])
    products = ("19d", "19e", "19k", "19j")
    frames = []
    for temperature in (26, 80):
        frame = pd.read_csv(data / f"Hantzsch/Hantzsch_{temperature}deg_results_HPLC.csv")
        for factor, levels in zip(factors, nominal, strict=True):
            delta = abs(frame[factor].to_numpy()[:, None] - levels)
            frame[factor] = np.where(delta.min(axis=1) <= 0.010, np.asarray(levels)[delta.argmin(axis=1)], np.nan)
        frame = frame.dropna(subset=list(factors)).assign(temperature=temperature)
        frames.append(frame)
        targets = [(f"Hantzsch {p}", f"{p}_y_HPLC_[%]", "yield") for p in products]
        yield from exact(frame, factors, targets, scope=f"{temperature} °C factorial slice")

    pooled = pd.concat(frames, ignore_index=True)
    targets += [(f"Hantzsch {p}", f"{p}_c_HPLC_[M]", "concentration") for p in products]
    yield from exact(pooled, (*factors, "temperature"), targets)


def analyze(data):
    for spec in DATASETS:
        frame = pd.read_csv(HTE_DIR / spec.relative_path)
        yield from exact(frame, spec.factors, [(spec.name, spec.target, "yield")], scope="SynBO reference")

    frame = pd.read_csv(data / "E1/raw_yields.csv")
    # The 16 °C, 0.00825 M substrate, 0.006928 M HBr cell is absent.
    core = frame.loc[~np.isclose(frame["c#HBr"], 0.006928)]
    targets = [("E1 13b", "yield", "yield"), ("E1 13b", "pc#E1DB02", "concentration")]
    e1_factors = ("temperature", "c#E1OH02", "c#HBr")
    yield from exact(core, e1_factors, targets)
    yield from exact(frame.loc[frame.temperature.ne(16)], e1_factors, targets, scope="complete temperatures")

    frame = pd.read_csv(data / "SN1_simple/raw_yields.csv")
    # The dispensing volumes uniquely identify the nominal starting concentrations.
    core = frame.loc[frame.temperature.isin([16, 26, 36, 56])]
    factors = ("temperature", "vol#SN1OH03", "vol#HBr")
    targets = [("SN1 14b", "yield", "yield"), ("SN1 14b", "pc#SN1Br03", "concentration")]
    yield from exact(core, factors, targets)

    frame = pd.read_csv(data / "SN1/raw_yields.csv")
    factors = ("Temperature", "c#SN1OH01", "c#HBr")
    # Round away float noise while keeping 0 and 2.29 μM HBr distinct.
    frame[list(factors)] = frame[list(factors)].round(8)
    frame["15b_concentration"] = frame["yield#SN1Br01"] * frame["c#SN1OH01"]
    targets = [
        ("SN1 15b", "yield#SN1Br01", "yield"), ("SN1 15d", "yield#SN1Br01s1", "yield"),
        ("SN1 15b", "15b_concentration", "concentration"), ("SN1 15d", "pc#SN1Br01s1", "concentration"),
    ]
    yield from exact(frame.loc[frame.Temperature.ne(6)], factors, targets)

    frame = pd.read_csv(data / "Ugi/raw_yields.csv")
    substrates = ("ic001", "ald001", "am001")
    factors = (*substrates, "ptsa")
    targets = [("Ugi 16e", "yield", "yield"), ("Ugi 16e", "IIO029A", "concentration")]
    # The source design measures a coarse factorial core and adds points on three faces.
    core = frame.loc[frame[list(substrates)].isin([0.12, 0.18, 0.24, 0.30]).all(axis=1)]
    yield from exact(core, factors, targets)
    yield from projected(frame, factors, targets, group_columns=substrates)

    yield from hantzsch(data)

    frame = pd.read_csv(data / "PBA/Dataset_PBA_composition.csv")
    b_site = ("Mn", "Fe", "Co", "Ni", "Cu")
    if not np.allclose(frame[list(b_site)].sum(axis=1), 1) or not np.allclose(frame["M1-Fe"] + frame["M1-Co"], 1):
        raise ValueError("Invalid PBA site fractions")
    factors = (*b_site, "M1-Fe")
    targets = [
        ("PBA styrene oxide", "Yield_of_styrene_oxide (%)", "yield"),
        ("PBA benzaldehyde", "Yield_of_benzaldehyde (%)", "yield"),
        ("PBA styrene oxide", "Selectivity_of_styrene_oxide (%)", "selectivity"),
    ]
    yield from projected(frame, factors, targets, group_columns=b_site)


def plot(results):
    exact_rows = results.loc[
        results.scope.isin(["factorial core", "SynBO reference"]) & results.scale.eq("yield")
    ]
    observed_rows = results.loc[results.scope.eq("all observed") & results.scale.eq("yield")]
    fig, axes = plt.subplots(
        2, 1, figsize=(8, 7.4), sharex=True,
        gridspec_kw={"height_ratios": [len(exact_rows), len(observed_rows)]},
    )
    fig.subplots_adjust(left=0.21, right=0.97, top=0.88, bottom=0.09, hspace=0.31)
    colors = ("#0E6379", "#65AABB", "#E8E8E8")
    for ax, rows, title in (
        (axes[0], exact_rows, "Complete factorial grids"),
        (axes[1], observed_rows, "All measured conditions in nonfactorial designs"),
    ):
        pos = np.arange(len(rows))
        left = np.zeros(len(rows))
        for col, label, color in zip(
            ("order_1", "order_2", "remaining_variance"),
            ("Order 1", "Order 2 increment", "Remaining variance"), colors, strict=True,
        ):
            values = rows[col].to_numpy() * 100
            ax.barh(pos, values, left=left, height=0.66, color=color, label=label)
            left += values
        ax.scatter(
            rows.permuted_expected_le_2 * 100, pos, s=23,
            facecolors="white", edgecolors="#202529", linewidths=0.8, zorder=3,
            label="Permutation mean (≤2)",
        )
        ax.set_yticks(pos, rows.response)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    order = (1, 2, 3, 0)
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.58, 0.985), frameon=False, ncol=4, fontsize=8,
    )
    axes[-1].set(xlabel="Share of measured yield variance (%)", xlim=(0, 100))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Robowski summary_of_reaction_yield_data directory")
    args = parser.parse_args()
    results = pd.DataFrame(analyze(args.data))
    (OUT / "results").mkdir(exist_ok=True)
    results.to_csv(OUT / "results/bartosz_low_order.csv", index=False, float_format="%.8f")
    fig = plot(results)
    fig.savefig(OUT / "figures/bartosz_low_order.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
