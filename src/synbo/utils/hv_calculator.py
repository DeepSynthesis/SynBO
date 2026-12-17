from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

MetricSettings = Mapping[str, Any]


def calculate_hypervolume_for_batch(
    prev_rxn_info: pd.DataFrame,
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSettings],
    batch_id: int | None = None,
    reference_point_multiplier: float = 1.0,
    cummax: bool = True,
) -> dict[str, Any]:
    """
    Calculate hypervolume (HV) for reaction optimization results.

    Args:
        prev_rxn_info: DataFrame containing previous reaction data with columns:
                       - opt_metrics columns (target values)
                       - 'batch' column (batch index for each reaction)
        opt_metrics: List of optimization metric column names
        opt_metric_settings: List of dictionaries with settings for each metric:
                            - 'opt_direct': 'max' or 'min'
                            - 'opt_range': [min_value, max_value]
                            - 'metric_weight': weight for multi-objective (optional)
        batch_id: Optional batch ID to calculate HV up to. If None, uses all data
        reference_point_multiplier: Multiplier for reference point (default: 1.0)

    Returns:
        Dictionary containing:
            - 'hv': Hypervolume value
            - 'hv_normalized': Normalized hypervolume (0 to 1)
            - 'total_hv': Total theoretical hypervolume (reference)
            - 'num_points': Number of points used in calculation
            - 'batch_id': Batch ID used for calculation
    """
    from pymoo.indicators.hv import HV

    if len(opt_metrics) != len(opt_metric_settings):
        raise ValueError("opt_metrics and opt_metric_settings must have same length")

    for metric in opt_metrics:
        if metric not in prev_rxn_info.columns:
            raise ValueError(f"Metric '{metric}' not found in prev_rxn_info")

    if "batch" not in prev_rxn_info.columns:
        raise ValueError("'batch' column not found in prev_rxn_info")

    if batch_id is not None:
        if cummax:
            df_filtered = prev_rxn_info[prev_rxn_info["batch"] <= batch_id].copy()
        else:
            df_filtered = prev_rxn_info[prev_rxn_info["batch"] == batch_id].copy()
    else:
        df_filtered = prev_rxn_info.copy()


    if len(df_filtered) == 0:
        raise ValueError(f"No data found for batch_id {batch_id}")

    data_raw = df_filtered[opt_metrics].values

    data_norm = _normalize_for_minimization(data_raw, opt_metric_settings)

    ref_point = np.array([reference_point_multiplier] * len(opt_metrics))

    if data_norm.shape[1] == 1:
        hv_value = float(max(0.0, ref_point[0] - data_norm.min()))
    else:
        hv_calculator = HV(ref_point=ref_point)
        hv_value = hv_calculator(data_norm)

    total_hv = np.prod(ref_point)

    hv_normalized = hv_value / total_hv if total_hv > 0 else 0.0

    result = {
        "hv": float(hv_value),
        "hv_normalized": float(hv_normalized),
        "total_hv": float(total_hv),
        "num_points": len(df_filtered),
        "batch_id": batch_id if batch_id is not None else df_filtered["batch"].max(),
    }

    return result


def calculate_hypervolume_by_batch(
    prev_rxn_info: pd.DataFrame,
    opt_metrics: Sequence[str],
    opt_metric_settings: Sequence[MetricSettings],
    reference_point_multiplier: float = 1.0,
    cummax: bool = True,
) -> pd.DataFrame:
    """
    Calculate hypervolume for each batch cumulatively.

    This function calculates the hypervolume at each batch, including all data
    from previous batches. This shows the progress of optimization over time.

    Args:
        prev_rxn_info: DataFrame containing previous reaction data with columns:
                       - opt_metrics columns (target values)
                       - 'batch' column (batch index for each reaction)
        opt_metrics: List of optimization metric column names
        opt_metric_settings: List of dictionaries with settings for each metric
        reference_point_multiplier: Multiplier for reference point (default: 1.0)

    Returns:
        DataFrame with columns:
            - 'batch': Batch index
            - 'hv': Hypervolume value
            - 'hv_normalized': Normalized hypervolume (0 to 1)
            - 'num_points': Cumulative number of points
    """
    batch_ids = sorted(prev_rxn_info["batch"].unique())

    results = []

    for batch_id in batch_ids:

        hv_result = calculate_hypervolume_for_batch(
            prev_rxn_info=prev_rxn_info,
            opt_metrics=opt_metrics,
            opt_metric_settings=opt_metric_settings,
            batch_id=batch_id,
            reference_point_multiplier=reference_point_multiplier,
            cummax=cummax,
        )

        results.append(
            {
                "batch": hv_result["batch_id"],
                "hv": hv_result["hv"],
                "hv_normalized": hv_result["hv_normalized"],
                "num_points": hv_result["num_points"],
            }
        )

    return pd.DataFrame(
        results,
        columns=["batch", "hv", "hv_normalized", "num_points"],
    )


def _normalize_for_minimization(
    data: np.ndarray,
    metric_settings: Sequence[MetricSettings],
) -> np.ndarray:
    """Normalize objectives to [0, 1] and orient them for minimization-based HV."""
    data = np.asarray(data, dtype=float)
    transformed = np.zeros_like(data)
    for index, setting in enumerate(metric_settings):
        lower, upper = setting["opt_range"]
        if upper < lower:
            raise ValueError("opt_range must be ordered as [lower, upper]")
        normalized = np.ones_like(data[:, index]) if upper == lower else (data[:, index] - lower) / (upper - lower)
        normalized = np.clip(normalized, 0.0, 1.0)
        direction = setting["opt_direct"]
        if direction == "min":
            transformed[:, index] = normalized
        elif direction == "max":
            transformed[:, index] = 1.0 - normalized
        else:
            raise ValueError(f"Unknown opt_direct '{direction}'. Use 'max' or 'min'.")
    return transformed
