from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class SubsetImportance:
    """One learned HCGP subset weight."""

    order: int
    indices: tuple[int, ...]
    reagent_types: tuple[str, ...]
    importance: float


def extract_subset_importance(kernel: Any, reagent_types: Sequence[str], *, order: int | None = None) -> list[SubsetImportance]:
    """Return combined subset coefficients ``alpha_r * w_{r,S}`` without ``sigma_f^2``."""
    reagent_types = _validate_reagent_types(reagent_types)
    max_order = int(kernel.max_order)
    if len(reagent_types) != len(kernel.descriptor_dims):
        raise ValueError("reagent_types must match the descriptor blocks in the fitted HCGP kernel")

    if order is None:
        orders = range(1, max_order + 1)
    else:
        order = int(order)
        if order < 1 or order > max_order:
            raise ValueError(f"order must be between 1 and the fitted HCGP maximum order ({max_order})")
        orders = (order,)

    results: list[SubsetImportance] = []
    with torch.no_grad():
        order_masses = kernel.order_masses.detach()
        for current_order in orders:
            indices = tuple(kernel.term_indices[current_order])
            term_weights = kernel.term_weights(current_order).detach()
            eta = order_masses[current_order - 1] * term_weights
            values = eta.to(device="cpu", dtype=torch.double).numpy()
            if len(indices) != len(values):
                raise RuntimeError("HCGP term indices and learned term weights have different lengths")
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                raise RuntimeError("HCGP produced non-finite or negative subset weights")

            for subset_indices, value in zip(indices, values, strict=True):
                subset_indices = tuple(int(index) for index in subset_indices)
                results.append(
                    SubsetImportance(
                        order=current_order,
                        indices=subset_indices,
                        reagent_types=tuple(reagent_types[index] for index in subset_indices),
                        importance=float(value),
                    )
                )

    return results


def allocate_reagent_importance(
    reagent_types: Sequence[str],
    subset_importance: Sequence[SubsetImportance],
) -> dict[str, float]:
    """Return normalized reagent-type importance from subset weights."""
    reagent_types = _validate_reagent_types(reagent_types)
    scores = dict.fromkeys(reagent_types, 0.0)

    for subset in subset_importance:
        if subset.order != len(subset.reagent_types) or subset.order < 1:
            raise ValueError("Each subset order must match its reagent types")
        unknown = set(subset.reagent_types) - set(scores)
        if unknown:
            raise ValueError(f"Subset contains unknown reagent types: {sorted(unknown)}")
        if not np.isfinite(subset.importance) or subset.importance < 0:
            raise ValueError("Subset importance must be finite and non-negative")

        allocated = subset.importance / subset.order
        for reagent_type in subset.reagent_types:
            scores[reagent_type] += allocated

    total = float(sum(scores.values()))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The total allocated reagent importance must be positive")
    return {reagent_type: float(importance / total) for reagent_type, importance in scores.items()}


def _validate_reagent_types(reagent_types: Sequence[str]) -> tuple[str, ...]:
    normalized = tuple(str(reagent_type) for reagent_type in reagent_types)
    if not normalized:
        raise ValueError("reagent_types cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("reagent_types must be unique")
    return normalized
