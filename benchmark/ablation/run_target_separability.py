"""Exact linear-programming target separability (Order-1 vs Order-2) across all 6 benchmarks."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/ablation/protocol/protocol_a"))
sys.path.insert(0, str(REPO / "benchmark/optimization/runners"))
import distance_calibrated as proto

OUT_DIR = Path(__file__).resolve().parent / "results/ablations"


def factor_matrix(codes: np.ndarray, order: int) -> csr_matrix:
    blocks = []
    rows = np.arange(len(codes))
    for degree in range(1, order + 1):
        for cols in combinations(range(codes.shape[1]), degree):
            levels, idx = np.unique(codes[:, cols], axis=0, return_inverse=True)
            blocks.append(csr_matrix((np.ones(len(rows)), (rows, idx)), shape=(len(rows), len(levels))))
    return hstack(blocks, format="csr")


def count_xor_rectangles(codes: np.ndarray, targets: np.ndarray) -> int:
    hit_idx = np.flatnonzero(targets)
    if len(hit_idx) > 2000:
        return -1
    lookup = {tuple(row): i for i, row in enumerate(codes)}
    rects = 0
    for p, q in combinations(hit_idx, 2):
        axes = np.flatnonzero(codes[p] != codes[q])
        if len(axes) != 2:
            continue
        a, b = codes[p].copy(), codes[q].copy()
        a[axes[0]], b[axes[0]] = b[axes[0]], a[axes[0]]
        r, s = lookup.get(tuple(a)), lookup.get(tuple(b))
        if r is not None and s is not None and not targets[r] and not targets[s]:
            rects += 1
    return rects


def check_lp(codes: np.ndarray, targets: np.ndarray, order: int):
    t0 = time.monotonic()
    features = factor_matrix(codes, order)
    signed = features.multiply(np.where(targets, 1.0, -1.0)[:, None]).tocsr()
    fit = linprog(
        np.zeros(features.shape[1]),
        A_ub=-signed,
        b_ub=-np.ones(len(codes)),
        bounds=(None, None),
        method="highs",
    )
    if fit.success:
        assert (signed @ fit.x).min() >= 1.0 - 1e-6
    elif fit.status != 2:
        raise RuntimeError(f"Unresolved LP status {fit.status}: {fit.message}")
    return bool(fit.success), features.shape[1], round(time.monotonic() - t0, 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in proto.CASES:
        task, _ = proto.load_case(case, "native")
        codes = task["codes"]
        targets = task["hit_mask"]
        n_factors = codes.shape[1]
        rects = count_xor_rectangles(codes, targets)
        max_orders = (1, 2) if n_factors == 2 else (1, 2, 3)
        for order in max_orders:
            # For TrpB (160,000 rows), order 3 has 32,000 columns and is huge; check order 1 & 2 first
            if case == "TrpB" and order == 3:
                continue
            sep, n_cols, sec = check_lp(codes, targets, order)
            rows.append(dict(
                task=case,
                dataset="B-H" if case.startswith("BH") else case,
                factors=n_factors,
                conditions=len(codes),
                targets=int(targets.sum()),
                order=order,
                lp_columns=n_cols,
                separable=sep,
                xor_rectangles=rects,
                seconds=sec,
            ))
            print(f"{case:10s} | d={n_factors} | N={len(codes):6d} | hits={int(targets.sum()):3d} | "
                  f"order={order} | sep={str(sep):5s} | xor={rects} | {sec:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    out = OUT_DIR / "08_target_separability.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
