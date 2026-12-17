"""Exact paired signed-rank tests and Holm correction for benchmarks."""

from itertools import product

import numpy as np
from scipy import stats


def signed_rank_exact(difference):
    """Two-sided conditional exact signed ranks, with Pratt zeros/tied midranks.

    B-H uses integer sums over the five tasks; scaling by 1/5 preserves all
    signs, zero differences and tied ranks, without truncating fractional costs.
    """
    d = np.asarray(difference)
    assert np.isfinite(d).all() and np.array_equal(d, np.rint(d))
    d = d.astype(np.int64)
    ranks2 = np.rint(2 * stats.rankdata(np.abs(d), method='average')).astype(int)
    weights = ranks2[d != 0]
    positive = int(ranks2[d > 0].sum())
    total = int(weights.sum())
    distribution = [1] + [0] * total
    occupied = 0
    for weight in weights:
        for score in range(occupied, -1, -1):
            distribution[score + weight] += distribution[score]
        occupied += weight
    denominator = 2 ** len(weights)
    assert sum(distribution) == denominator
    tail = min(sum(distribution[:positive + 1]), sum(distribution[positive:]))
    return {'p_raw': min(1., 2 * tail / denominator), 'W_positive': positive / 2,
        'W_negative': (total - positive) / 2, 'nonzero_pairs': int((d != 0).sum()),
        'zero_pairs': int((d == 0).sum()),
        'rank_biserial_synbo_advantage': (2 * positive - total) / total if total else 0.}


def holm(pvalues):
    p = np.asarray(pvalues, float)
    assert np.isfinite(p).all()
    order = np.argsort(p, kind='stable')
    adjusted = np.empty(len(p), float)
    adjusted[order] = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    assert np.all(adjusted >= p - 1e-15)
    assert np.all(np.diff(adjusted[order]) >= -1e-15)
    return adjusted


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'


def validate_test():
    # Independent exhaustive sign enumeration on small tied/zero examples.
    examples = [[0, 0, 0], [0, 1, -1, 2, 2, -3], [1, 1, 1, 1], [-2, 0, 3, -3, 4, 4, -1]]
    for values in examples:
        d = np.asarray(values)
        r = stats.rankdata(np.abs(d))
        nz = d != 0
        observed = abs(float(np.sum(np.sign(d[nz]) * r[nz])))
        statistics = [abs(float(np.dot(signs, r[nz]))) for signs in product([-1, 1], repeat=int(nz.sum()))]
        expected = np.mean(np.asarray(statistics) >= observed - 1e-12)
        assert abs(signed_rank_exact(d)['p_raw'] - expected) < 1e-14
    return len(examples)
