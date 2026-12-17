from collections.abc import Mapping, Sequence
from itertools import combinations
from math import prod
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from synbo.anal import SubsetImportance, allocate_reagent_importance, extract_subset_importance
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.sg_model import HCGPSurrogateModel
from synbo.descriptor.desc_proc import normalize_desc_dict, reaction_list_to_descriptor_array, refine_desc_dict

MetricSetting = Mapping[str, Any]

__all__ = [
    "analyze_reagent_importance_raw",
    "analyze_reagent_importance",
]


def analyze_reagent_importance(
    prev_rxn: pd.DataFrame,
    *,
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
    reagent_types: Sequence[str],
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSetting],
    desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
    refine_desc: str = "auto_select",
    device: str | torch.device = "auto",
    max_order: int = 3,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Fit HCGP and return projected reagent-type covariance importance."""
    reagent_importance, _ = _analyze_projected_importance(
        prev_rxn,
        desc_dict=desc_dict,
        condition_dict=condition_dict,
        reagent_types=reagent_types,
        opt_metrics=opt_metrics,
        opt_metric_settings=opt_metric_settings,
        desc_normalize=desc_normalize,
        refine_desc=refine_desc,
        device=device,
        max_order=max_order,
        random_seed=random_seed,
    )
    return reagent_importance


def _analyze_projected_importance(
    prev_rxn: pd.DataFrame,
    *,
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
    reagent_types: Sequence[str],
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSetting],
    desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
    refine_desc: str = "auto_select",
    device: str | torch.device = "auto",
    max_order: int = 3,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit once and return aligned reagent and projected subset importance."""
    fitted_result = _fit_hcgp_kernels(
        prev_rxn,
        desc_dict=desc_dict,
        condition_dict=condition_dict,
        reagent_types=reagent_types,
        opt_metrics=opt_metrics,
        opt_metric_settings=opt_metric_settings,
        desc_normalize=desc_normalize,
        refine_desc=refine_desc,
        device=device,
        max_order=max_order,
        random_seed=random_seed,
        _return_processed_desc=True,
    )
    fitted_kernels, processed_desc = fitted_result

    reagent_types = tuple(reagent_types)
    reagent_records: list[dict[str, Any]] = []
    combination_records: list[dict[str, Any]] = []
    for metric, kernel in fitted_kernels:
        projected_subsets = _project_centered_subset_importance(
            kernel,
            reagent_types,
            processed_desc=processed_desc,
            condition_dict=condition_dict,
        )
        total_mass = float(sum(subset.importance for subset in projected_subsets))
        if not np.isfinite(total_mass) or total_mass <= 0.0:
            raise RuntimeError("Projected HCGP subset importance must have positive mass")

        reagent_importance = allocate_reagent_importance(
            reagent_types,
            projected_subsets,
        )
        reagent_records.extend(
            {
                "metric": metric,
                "reagent_type": reagent_type,
                "importance": reagent_importance[reagent_type],
            }
            for reagent_type in reagent_types
        )
        combination_records.extend(
            {
                "metric": metric,
                "order": subset.order,
                "reagent_combination": "|".join(subset.reagent_types),
                "importance": subset.importance / total_mass,
            }
            for subset in projected_subsets
        )

    reagent_result = pd.DataFrame.from_records(
        reagent_records,
        columns=["metric", "reagent_type", "importance"],
    )
    reagent_result = _sort_importance_frame(
        reagent_result,
        opt_metrics=opt_metrics,
        item_column="reagent_type",
        item_order=reagent_types,
    )

    combination_result = pd.DataFrame.from_records(
        combination_records,
        columns=["metric", "order", "reagent_combination", "importance"],
    )
    metric_order = {metric: index for index, metric in enumerate(opt_metrics)}
    combination_result["_metric_order"] = combination_result["metric"].map(metric_order)
    combination_result = combination_result.sort_values(
        ["_metric_order", "order", "importance", "reagent_combination"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    combination_result = combination_result.drop(columns="_metric_order").reset_index(drop=True)
    return reagent_result, combination_result


def analyze_reagent_importance_raw(
    prev_rxn: pd.DataFrame,
    *,
    order: int,
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
    reagent_types: Sequence[str],
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSetting],
    desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
    refine_desc: str = "auto_select",
    device: str | torch.device = "auto",
    max_order: int = 3,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Return HCGP coefficients ``alpha_r * w_{r,S}`` at the requested order r."""
    order = int(order)
    if order < 1:
        raise ValueError("order must be a positive integer")
    maximum_order = min(int(max_order), len(reagent_types))
    if order > maximum_order:
        raise ValueError(f"order must not exceed the fitted HCGP maximum order " f"({maximum_order})")

    fitted_kernels = _fit_hcgp_kernels(
        prev_rxn,
        desc_dict=desc_dict,
        condition_dict=condition_dict,
        reagent_types=reagent_types,
        opt_metrics=opt_metrics,
        opt_metric_settings=opt_metric_settings,
        desc_normalize=desc_normalize,
        refine_desc=refine_desc,
        device=device,
        max_order=max_order,
        random_seed=random_seed,
    )

    records: list[dict[str, Any]] = []
    for metric, kernel in fitted_kernels:
        records.extend(
            {
                "metric": metric,
                "order": subset.order,
                "reagent_combination": subset.reagent_types,
                "importance": subset.importance,
            }
            for subset in extract_subset_importance(
                kernel,
                reagent_types,
                order=order,
            )
        )

    result = pd.DataFrame.from_records(
        records,
        columns=["metric", "order", "reagent_combination", "importance"],
    )
    metric_order = {metric: index for index, metric in enumerate(opt_metrics)}
    result["_metric_order"] = result["metric"].map(metric_order)
    result = result.sort_values(
        ["_metric_order", "importance", "reagent_combination"],
        ascending=[True, False, True],
        kind="stable",
    )
    return result.drop(columns="_metric_order").reset_index(drop=True)


def _fit_hcgp_kernels(
    prev_rxn: pd.DataFrame,
    *,
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
    reagent_types: Sequence[str],
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSetting],
    desc_normalize: Literal["minmax", "zscore", "l2", "none"],
    refine_desc: str,
    device: str | torch.device,
    max_order: int,
    random_seed: int,
    _return_processed_desc: bool = False,
) -> list[tuple[str, Any]] | tuple[list[tuple[str, Any]], dict[str, pd.DataFrame]]:
    prev_rxn, reagent_types, opt_metrics = _validate_analysis_inputs(
        prev_rxn,
        desc_dict=desc_dict,
        condition_dict=condition_dict,
        reagent_types=reagent_types,
        opt_metrics=opt_metrics,
        opt_metric_settings=opt_metric_settings,
    )
    if max_order < 1 or max_order > 3:
        raise ValueError("max_order must be 1, 2, or 3")

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    resolved_device = _resolve_device(device)

    selected_desc = {reagent_type: desc_dict[reagent_type] for reagent_type in reagent_types}
    processed_desc = refine_desc_dict(
        selected_desc,
        reagent_types,
        refine_desc,
    )
    processed_desc = normalize_desc_dict(
        processed_desc,
        condition_dict,
        reagent_types,
        desc_normalize,
    )
    descriptor_dims = tuple(processed_desc[reagent_type].shape[1] for reagent_type in reagent_types)
    training_x = reaction_list_to_descriptor_array(
        prev_rxn,
        processed_desc,
        reagent_types,
    )
    training_x_tensor = torch.as_tensor(
        training_x,
        dtype=torch.double,
        device=resolved_device,
    )

    tables = [processed_desc[k].loc[list(condition_dict[k])].to_numpy() for k in reagent_types]
    size = prod(len(table) for table in tables)
    counts = [np.full(len(table), size // len(table)) for table in tables]
    geometry = LibraryGeometry.from_counts(tables, counts)
    raw_targets = prev_rxn.loc[:, opt_metrics].to_numpy(dtype=float)
    scaled_targets = standardize_outcomes(raw_targets)
    fitted_kernels: list[tuple[str, Any]] = []
    for metric_index, (metric, setting) in enumerate(zip(opt_metrics, opt_metric_settings, strict=True)):
        direction = setting.get("opt_direct", "max")
        if direction not in {"max", "min"}:
            raise ValueError(f"Unsupported opt_direct for metric {metric!r}: {direction!r}")
        metric_weight = float(setting.get("metric_weight", 1.0))
        if not np.isfinite(metric_weight) or metric_weight <= 0:
            raise ValueError(f"metric_weight for metric {metric!r} must be positive")
        target = scaled_targets[:, metric_index].copy()
        if direction == "min":
            target *= -1.0
        target *= metric_weight
        target_tensor = torch.as_tensor(
            target[:, None],
            dtype=torch.double,
            device=resolved_device,
        )

        surrogate = HCGPSurrogateModel(
            num_dims=training_x_tensor.shape[1],
            device=str(resolved_device),
            descriptor_dims=descriptor_dims,
            max_order=max_order,
        )
        surrogate._geometry = geometry
        surrogate.fit(training_x_tensor, target_tensor)
        kernel = surrogate.model.covar_module.base_kernel
        fitted_kernels.append((metric, kernel))

    if _return_processed_desc:
        return fitted_kernels, processed_desc
    return fitted_kernels


def _project_centered_subset_importance(
    kernel: Any,
    reagent_types: Sequence[str],
    *,
    processed_desc: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
) -> list[SubsetImportance]:
    """Return centered subset importance over the candidate space."""
    reagent_types = tuple(reagent_types)
    constant_mass, centered_mass = _component_kernel_projection_masses(
        kernel,
        reagent_types,
        processed_desc=processed_desc,
        condition_dict=condition_dict,
    )

    projected_mass: dict[tuple[int, ...], float] = {}
    for raw_subset in extract_subset_importance(kernel, reagent_types):
        source_indices = raw_subset.indices
        for target_order in range(1, len(source_indices) + 1):
            for target_indices in combinations(
                source_indices,
                target_order,
            ):
                target_set = set(target_indices)
                mass = raw_subset.importance
                for factor_index in source_indices:
                    mass *= centered_mass[factor_index] if factor_index in target_set else constant_mass[factor_index]
                projected_mass[target_indices] = projected_mass.get(target_indices, 0.0) + mass

    return [
        SubsetImportance(
            order=len(indices),
            indices=indices,
            reagent_types=tuple(reagent_types[index] for index in indices),
            importance=mass,
        )
        for indices, mass in sorted(projected_mass.items())
    ]


def _component_kernel_projection_masses(
    kernel: Any,
    reagent_types: Sequence[str],
    *,
    processed_desc: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return constant and centered covariance mass for every kernel block."""
    reagent_types = tuple(reagent_types)
    descriptor_dims = tuple(int(value) for value in kernel.descriptor_dims)
    if len(reagent_types) != len(descriptor_dims):
        raise ValueError("reagent_types must match the fitted HCGP descriptor blocks")
    if len(kernel.component_kernels) != len(descriptor_dims):
        raise ValueError("HCGP component kernels must match its descriptor blocks")

    reference = kernel.order_masses
    total_dims = sum(descriptor_dims)
    constant_values: list[float] = []
    centered_values: list[float] = []
    start = 0
    with torch.no_grad():
        for index, (reagent_type, block_dim) in enumerate(zip(reagent_types, descriptor_dims, strict=True)):
            candidate_names = list(condition_dict[reagent_type])
            candidate_desc = processed_desc[reagent_type].loc[candidate_names]
            if candidate_desc.shape[1] != block_dim:
                raise ValueError(f"Descriptor dimension for {reagent_type!r} does not " f"match its fitted HCGP block")
            if candidate_desc.empty:
                raise ValueError(f"Candidate space for {reagent_type!r} cannot be empty")

            block_values = torch.as_tensor(
                candidate_desc.to_numpy(dtype=float, copy=True),
                dtype=reference.dtype,
                device=reference.device,
            )
            block_input = torch.zeros(
                (len(candidate_desc), total_dims),
                dtype=reference.dtype,
                device=reference.device,
            )
            block_input[:, start : start + block_dim] = block_values
            gram = kernel.component_kernels[index](
                block_input,
                block_input,
            ).to_dense()
            gram_mean = gram.mean()
            centered = gram - gram.mean(dim=0, keepdim=True) - gram.mean(dim=1, keepdim=True) + gram_mean
            constant = float(gram_mean)
            variable = float(centered.diagonal().mean())
            scale = max(
                1.0,
                abs(float(gram.diagonal().mean())),
            )
            tolerance = 1e-10 * scale
            if constant < -tolerance or variable < -tolerance:
                raise RuntimeError(f"Kernel projection for {reagent_type!r} produced " "negative covariance mass")
            constant_values.append(max(constant, 0.0))
            centered_values.append(max(variable, 0.0))
            start += block_dim

    return (
        np.asarray(constant_values, dtype=float),
        np.asarray(centered_values, dtype=float),
    )


def _validate_analysis_inputs(
    prev_rxn: pd.DataFrame,
    *,
    desc_dict: Mapping[str, pd.DataFrame],
    condition_dict: Mapping[str, Sequence[Any]],
    reagent_types: Sequence[str],
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSetting],
) -> tuple[pd.DataFrame, tuple[str, ...], tuple[str, ...]]:
    if not isinstance(prev_rxn, pd.DataFrame):
        raise TypeError("prev_rxn must be a pandas DataFrame")
    if prev_rxn.empty:
        raise ValueError("prev_rxn cannot be empty")

    reagent_types = tuple(str(value) for value in reagent_types)
    opt_metrics = tuple(str(value) for value in opt_metrics)
    if not reagent_types or len(set(reagent_types)) != len(reagent_types):
        raise ValueError("reagent_types must contain unique names")
    if not opt_metrics or len(set(opt_metrics)) != len(opt_metrics):
        raise ValueError("opt_metrics must contain unique names")
    if len(opt_metric_settings) != len(opt_metrics):
        raise ValueError("opt_metric_settings must contain one entry per optimization metric")

    required_columns = set(reagent_types) | set(opt_metrics)
    missing_columns = required_columns - set(prev_rxn.columns)
    if missing_columns:
        raise ValueError(f"prev_rxn is missing required columns: {sorted(missing_columns)}")
    missing_descriptors = set(reagent_types) - set(desc_dict)
    if missing_descriptors:
        raise ValueError(f"desc_dict is missing reagent types: {sorted(missing_descriptors)}")
    missing_conditions = set(reagent_types) - set(condition_dict)
    if missing_conditions:
        raise ValueError(f"condition_dict is missing reagent types: {sorted(missing_conditions)}")

    result = prev_rxn.loc[:, [*reagent_types, *opt_metrics]].copy()
    reagent_columns = list(reagent_types)
    result.loc[:, reagent_columns] = result.loc[:, reagent_columns].astype(str)
    for metric in opt_metrics:
        result[metric] = pd.to_numeric(result[metric], errors="coerce")
    if result.loc[:, list(opt_metrics)].isna().to_numpy().any():
        raise ValueError("prev_rxn contains missing or non-numeric optimization metrics")
    return result, reagent_types, opt_metrics


def _resolve_device(
    device: str | torch.device,
) -> torch.device:
    if isinstance(device, torch.device):
        requested = device
    elif device == "auto":
        requested = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        requested = torch.device(device)

    if requested.type != "cuda":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if requested.index is not None and requested.index >= torch.cuda.device_count():
        return torch.device("cpu")
    return requested


def _sort_importance_frame(
    frame: pd.DataFrame,
    *,
    opt_metrics: Sequence[str],
    item_column: str,
    item_order: Sequence[Any],
) -> pd.DataFrame:
    metric_order = {metric: index for index, metric in enumerate(opt_metrics)}
    stable_item_order = {item: index for index, item in enumerate(item_order)}
    frame["_metric_order"] = frame["metric"].map(metric_order)
    frame["_item_order"] = frame[item_column].map(stable_item_order)
    frame = frame.sort_values(
        ["_metric_order", "importance", "_item_order"],
        ascending=[True, False, True],
        kind="stable",
    )
    return frame.drop(
        columns=["_metric_order", "_item_order"],
    ).reset_index(drop=True)
