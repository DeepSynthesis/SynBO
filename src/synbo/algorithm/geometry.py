"""Matérn prior scales from the descriptors of the complete feasible library."""
from dataclasses import dataclass

import numpy as np


def _scale(squared):
    # Keep a nonsingular prior for constant and singleton domains.
    return max(0.5, float(np.sqrt(squared)))


@dataclass(frozen=True)
class LibraryGeometry:
    blocks: tuple[float, ...]
    flat: float

    @classmethod
    def from_counts(cls, levels, counts):
        """Level identities are equally weighted within a block. For the flat GP,
        each feasible candidate contributes once, including shared factor levels.
        The RMS pairwise distance over distinct pairs equals sqrt(2 * sample variance trace).
        """
        block_scales = []
        flat_variance = 0.0
        size = None
        for table, frequency in zip(levels, counts, strict=True):
            table = np.asarray(table, dtype=np.float64)
            frequency = np.asarray(frequency)
            if table.ndim != 2 or frequency.shape != (len(table),) or np.any(frequency < 0):
                raise ValueError("Invalid descriptor table or candidate counts")
            present = frequency > 0
            values, weights = table[present], frequency[present]
            n = int(weights.sum())
            if not n or (size is not None and size != n) or not np.isfinite(values).all():
                raise ValueError("Expected finite descriptors and consistent candidate counts")
            size = n
            block_scales.append(_scale(2.0 * values.var(axis=0, ddof=1).sum() if len(values) > 1 else 0))
            if n > 1:
                centered = values - np.average(values, axis=0, weights=weights)
                flat_variance += 2.0 * (weights @ np.einsum("ij,ij->i", centered, centered)) / (n - 1)
        if size is None:
            raise ValueError("Expected at least one descriptor block")
        return cls(tuple(block_scales), _scale(flat_variance))

    @classmethod
    def from_codes(cls, levels, codes):
        if codes.ndim != 2 or codes.shape[1] != len(levels):
            raise ValueError("Expected one code per descriptor block")
        counts = [np.bincount(column, minlength=len(table))
                  for column, table in zip(codes.T, levels, strict=True)]
        return cls.from_counts(levels, counts)

    @classmethod
    def from_rows(cls, rows, dims):
        """Dense-only callers identify factor levels by their descriptor rows."""
        if sum(dims) != rows.shape[1]:
            raise ValueError("Descriptor dimensions do not match the candidate rows")
        blocks = np.split(rows, np.cumsum(dims)[:-1], axis=1)
        tables, counts = zip(*(np.unique(block, axis=0, return_counts=True) for block in blocks))
        return cls.from_counts(tables, counts)


def candidate_order(size, seed):
    """Stable candidate priority for acquisition ties throughout one campaign."""
    return np.random.default_rng(np.random.SeedSequence([20261125, seed])).permutation(size)


def remaining_candidates(size, selected, seed):
    order = candidate_order(size, seed)
    available = np.ones(size, dtype=bool)
    available[selected] = False
    return order[available[order]]
