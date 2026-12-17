"""Reanalyze the Biginelli HPLC grid and DPE bromination Table S10."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import re

from bartosz_low_order import exact
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

OUTPUT = Path(__file__).resolve().parent / "results"


def biginelli(path: Path):
    frame = pd.read_csv(path)
    nominal = {
        "c#methoxybenzaldehyde": (0.120, 0.575, 1.017),
        "c#ethyl_acetoacetate": (0.120, 0.575, 1.017),
        "c#urea": (0.105, 0.400, 0.687, 0.975),
        "c#CSA": (0.110, 0.408, 0.697, 0.985),
    }
    for factor, centers in nominal.items():
        delta = np.abs(frame[factor].to_numpy()[:, None] - centers)
        if not np.all(delta.min(axis=1) < 0.02):
            raise ValueError(f"Unexpected concentration for {factor}")
        frame[factor] = np.asarray(centers)[delta.argmin(axis=1)]
    if len(frame) != 144:
        raise ValueError("Expected the 144 HPLC conditions")
    targets = [
        (f"Biginelli {name}", f"{code}_{suffix}_HPLC", scale)
        for name, code in (("1", "dm065"), ("2", "dm133"), ("8a", "dm138"))
        for suffix, scale in (("y", "yield"), ("c", "concentration"))
    ]
    yield from exact(frame, tuple(nominal), targets, scope="full HPLC grid")
    for factor, centers in nominal.items():
        for center in centers:
            subset = frame.loc[frame[factor].ne(center)]
            yield from exact(subset, tuple(nominal), targets, scope=f"omit {factor}={center:g} M")


def dpe_table(text: str) -> pd.DataFrame:
    table = text.split("Table S10. A list of reaction conditions", 1)[1].split(
        "5.5. Hyperspace Visualization", 1
    )[0]
    rows = [
        line.split() for line in table.splitlines()
        if re.fullmatch(r"\s*\d+(?:\s+\d+\.\d+){7}\s*", line)
    ]
    frame = pd.DataFrame(rows, columns=["index", "TBABr", "Br2", "DPE", "P1", "P2", "P3", "P4"]).astype(float)
    if frame["index"].tolist() != list(range(1, 55)) or frame.duplicated(["TBABr", "Br2", "DPE"]).any():
        raise ValueError("Expected 54 distinct conditions in Table S10")
    return frame


def polynomial_design(z: np.ndarray) -> tuple[np.ndarray, ...]:
    additive = np.column_stack((np.ones(len(z)), z, z**2))
    pairs = np.column_stack([z[:, i] * z[:, j] for i, j in combinations(range(z.shape[1]), 2)])
    pairwise = np.column_stack((additive, pairs))
    return additive, pairwise, np.column_stack((pairwise, z.prod(axis=1)))


def dpe(path: Path):
    frame = dpe_table(path.read_text())
    x = frame[["TBABr", "Br2", "DPE"]].to_numpy()
    products = ["P1", "P2", "P3", "P4"]
    measured = frame[products].to_numpy()
    for scope, y in (("as published", measured), ("capped at 100%", np.minimum(measured, 100))):
        error = np.zeros((3, len(products)))
        baseline = np.zeros(len(products))
        for train, test in LeaveOneOut().split(x):
            scaler = StandardScaler().fit(x[train])
            train_designs = polynomial_design(scaler.transform(x[train]))
            test_designs = polynomial_design(scaler.transform(x[test]))
            baseline += ((y[test] - y[train].mean(axis=0)) ** 2).sum(axis=0)
            for i, (train_design, test_design) in enumerate(zip(train_designs, test_designs, strict=True)):
                coefficients = np.linalg.lstsq(train_design, y[train], rcond=None)[0]
                error[i] += ((y[test] - test_design @ coefficients) ** 2).sum(axis=0)
        for product, scores in zip(products, (1 - error / baseline).T, strict=True):
            yield dict(
                product=product, scope=scope, n=len(frame), loo_r2_order_1=scores[0],
                loo_r2_le_2=scores[1], loo_r2_le_3=scores[2],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("biginelli_csv", type=Path)
    parser.add_argument("bromination_si_text", type=Path, help="Text from pdftotext -layout")
    args = parser.parse_args()
    pd.DataFrame(biginelli(args.biginelli_csv)).to_csv(
        OUTPUT / "bartosz_biginelli_fanova.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(dpe(args.bromination_si_text)).to_csv(
        OUTPUT / "bartosz_dpe_loo.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
