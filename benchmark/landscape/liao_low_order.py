"""Interaction order in non-Pd HTE data from the Liao group."""

from __future__ import annotations

import argparse
from itertools import combinations, product
from math import prod
from pathlib import Path
import re

from bartosz_low_order import exact, projected, result
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr
from sklearn.model_selection import KFold

OUTPUT = Path(__file__).resolve().parent / "results"
SUBSTRATES = ("sub_1_smiles", "sub_2_smiles")
AMIDE_RECIPE = ("Activation_ID", "Additive_ID", "Base_ID")
AMIDE_BLOCKS = (
    (("R8", "R9"), ("A2", "A7", "A9"), ("B3", "B4", "B7")),
    (("R8", "R9"), ("A2", "A7", "A9", "A11"), ("B3", "B7")),
)
CU_FACTORS = ("sub_1_smiles", "ligands", "solvents", "catalysts_index")


def largest_complete_grids(frame, factors):
    """Find maximal-size subgrids with at least two levels on every axis."""
    axes = tuple(tuple(sorted(frame[c].unique())) for c in factors)
    observed = set(frame[list(factors)].itertuples(index=False, name=None))
    if len(observed) != len(frame) or frame[list(factors)].isna().any().any():
        raise ValueError("Expected one row per measured cell")
    missing = sorted(set(product(*axes)) - observed)
    visited = set()
    best = set()
    best_size = 0

    def search(levels):
        nonlocal best_size
        size = prod(map(len, levels))
        if levels in visited or size < best_size:
            return
        visited.add(levels)
        for cell in missing:
            if all(value in axis for value, axis in zip(cell, levels, strict=True)):
                # Every complete subgrid must drop a coordinate of this missing cell.
                for i, (value, axis) in enumerate(zip(cell, levels, strict=True)):
                    if len(axis) > 2:
                        remaining = tuple(x for x in axis if x != value)
                        search((*levels[:i], remaining, *levels[i + 1:]))
                return
        if size > best_size:
            best.clear()
            best_size = size
        best.add(levels)

    search(axes)
    for levels in sorted(best):
        yield frame.loc[np.logical_and.reduce([
            frame[c].isin(axis) for c, axis in zip(factors, levels, strict=True)
        ])]


def largest_substrate_rectangles(frame):
    """Enumerate maximal-volume complete amine × acid rectangles."""
    amine, acid = SUBSTRATES
    neighbors = {key: frozenset(values) for key, values in frame.groupby(amine)[acid]}
    acid_sets = set()
    for pool in neighbors.values():
        acid_sets |= {pool} | {pool & acids for acids in acid_sets}
    rectangles = []
    best_size = 0
    for acids in acid_sets:
        amines = tuple(a for a, pool in neighbors.items() if acids <= pool)
        size = len(acids) * len(amines)
        if len(acids) < 2 or len(amines) < 2 or size < best_size:
            continue
        if size > best_size:
            rectangles.clear()
            best_size = size
        rectangles.append((amines, tuple(sorted(acids))))
    return sorted(rectangles)


def amide_designs(frame):
    """Sparse indicator matrices for nested order-one and order-two projections."""
    rows = np.arange(len(frame))
    blocks = [csr_matrix(np.ones((len(frame), 1)))]
    for order in (1, 2):
        for subset in combinations((*SUBSTRATES, *AMIDE_RECIPE), order):
            codes, levels = pd.factorize(pd.MultiIndex.from_frame(frame[list(subset)]))
            blocks.append(csr_matrix((np.ones(len(frame)), (rows, codes)), shape=(len(frame), len(levels))))
        yield hstack(blocks, format="csr")


def solve(design, y):
    fit = lsqr(design, y, atol=1e-9, btol=1e-9, iter_lim=4000)
    if fit[1] not in (1, 2):
        raise ValueError(f"Sparse least squares terminated with status {fit[1]}")
    return fit[0]


def amide_cv(designs, y, group_ids):
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    error = np.zeros(len(designs))
    baseline = 0.0
    for _, held_out in splitter.split(np.arange(group_ids.max() + 1)):
        test = np.isin(group_ids, held_out)
        train = ~test
        baseline += ((y[test] - y[train].mean()) ** 2).sum()
        for i, design in enumerate(designs):
            prediction = design[test] @ solve(design[train], y[train])
            error[i] += ((y[test] - prediction) ** 2).sum()
    return 1 - error / baseline


def amide(data):
    frame = pd.read_csv(
        data / "amide/data/all_HTE_with_condition.csv",
        usecols=["condition_id", *SUBSTRATES, *AMIDE_RECIPE, "yield"],
    )
    factors = (*SUBSTRATES, *AMIDE_RECIPE)
    if frame[[*factors, "yield"]].isna().any().any() or len(frame) != 47015:
        raise ValueError("Unexpected version of the released amide table")
    # IDs 2–96 are the 95 recipes represented across the substrate panel.
    # Average repeated measurements and condition IDs with identical component levels.
    frame = frame.loc[frame.condition_id.between(2, 96)].groupby(list(factors), as_index=False)["yield"].mean()
    frame["substrate_pair"] = frame.groupby(list(SUBSTRATES)).ngroup()
    targets = [("Amide coupling", "yield", "yield")]

    for recipe in AMIDE_BLOCKS:
        name = " × ".join(str(len(axis)) for axis in recipe)
        block = frame.loc[np.logical_and.reduce([
            frame[c].isin(axis) for c, axis in zip(AMIDE_RECIPE, recipe, strict=True)
        ])]
        coverage = block.substrate_pair.value_counts()
        complete = block.loc[block.substrate_pair.isin(coverage.index[coverage.eq(prod(map(len, recipe)))])]
        yield from exact(complete, ("substrate_pair", *AMIDE_RECIPE), targets, scope=f"{name} recipes, all complete pairs")
        for i, (amines, acids) in enumerate(largest_substrate_rectangles(complete), start=1):
            core = complete.loc[complete[SUBSTRATES[0]].isin(amines) & complete[SUBSTRATES[1]].isin(acids)]
            yield from exact(core, factors, targets, scope=f"{name} recipes, largest substrate rectangle {i}")

    y = frame["yield"].to_numpy()
    total = ((y - y.mean()) ** 2).sum()
    designs = tuple(amide_designs(frame))
    r1, r2 = [1 - ((y - design @ solve(design, y)) ** 2).sum() / total for design in designs]
    cells = amide_cv(designs, y, np.arange(len(frame)))
    pairs = amide_cv(designs, y, frame.substrate_pair.to_numpy())
    yield result(
        "Amide coupling", "all observed recipe cells", "yield", "nested projection",
        frame, factors, "yield", np.array([r1, r2 - r1, 1 - r2]), np.nan,
        cell_cv_r2_main=cells[0], cell_cv_r2_le_2=cells[1],
        grouped_cv_r2_main=pairs[0], grouped_cv_r2_le_2=pairs[1],
    )


def nickel(data):
    table = (data / "nickel.txt").read_text().rsplit("Table S24. UPLC-MS data for P3-P10.", 1)[1]
    rows = [
        line.split() for line in table.splitlines()
        if re.fullmatch(r"\s*P\d+\s+Ni\d+\s+SiH\d+\s+\d+\.\d+\s+\d+\.\d+\s*", line)
    ]
    frame = pd.DataFrame(
        rows, columns=["reaction", "precatalyst", "silane", "P/IS", "normalised P/IS"],
    ).astype({"P/IS": float, "normalised P/IS": float})
    if len(frame) != 192:
        raise ValueError("Expected all 192 UPLC-MS measurements from Table S24")
    targets = [
        ("Ni asymmetric cross-coupling", "P/IS", "UPLC response ratio"),
        ("Ni asymmetric cross-coupling", "normalised P/IS", "normalised UPLC response ratio"),
    ]
    yield from exact(frame, ("reaction", "precatalyst", "silane"), targets, scope="Table S24 complete grid")


def copper(data):
    for stem, name in (("acceptor", "acceptor"), ("donor_acceptor", "donor–acceptor")):
        frame = pd.concat(pd.read_excel(data / f"copper/{stem}_HTE.xlsx", sheet_name=None).values())
        targets = [(f"Cu fluorocyclopropanation, {name}", "ee", "ee")]
        for i, grid in enumerate(largest_complete_grids(frame, CU_FACTORS), start=1):
            yield from exact(grid, CU_FACTORS, targets, scope=f"largest complete grid {i}")
        yield from projected(frame, CU_FACTORS, targets, group_columns=CU_FACTORS)


def ruthenium(data):
    directory = data / "Dataset_carbamate_synthesis 01-03"
    panels = (
        ("modeling set (480)_0103.xlsx", "phenol", "modeling panel"),
        ("component-disjoint validation set (180)_0103.xlsx", "phenol", "component-disjoint panel"),
        ("class-shift validation set (96)_0103.xlsx", "alcohol", "class-shift panel"),
    )
    for filename, partner, scope in panels:
        frame = pd.read_excel(directory / filename)
        targets = [("Ru nitrene C–O coupling", "yield (%)", "yield")]
        yield from exact(frame, ("dioxazolone", partner), targets, scope=scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing the four source datasets")
    args = parser.parse_args()
    rows = [row for run in (amide, nickel, copper, ruthenium) for row in run(args.data)]
    pd.DataFrame(rows).to_csv(OUTPUT / "liao_low_order.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
