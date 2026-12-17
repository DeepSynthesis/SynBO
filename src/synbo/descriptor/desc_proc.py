from itertools import product
from collections.abc import Sequence
from typing import Any, Literal
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
from sklearn.preprocessing import MinMaxScaler, StandardScaler, Normalizer
import numpy as np
import pandas as pd

from synbo.utils.logger import console
from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event

MAX_TOTAL_DIMS = 200
EVAL_STEP = 0.05

MIN_THRESHOLD = 0.5


def cartesian_product_3d(
    arr: Sequence[Sequence[Any] | np.ndarray],
    data_type: type,
    info: str = "",
    progress_level: int = 2,
    reporter: ReporterLike = None,
) -> np.ndarray:
    """Create cartesian product of 3D array with rich progress bar.

    Args:
        arr: List of lists containing arrays to combine
        data_type: Data type for output array

    Returns:
        NumPy array containing cartesian product
    """
    if not arr or any(len(group) == 0 for group in arr):
        raise ValueError("Cannot build a Cartesian product from empty descriptor or condition blocks")
    reporter = coerce_reporter(reporter)
    cartesian_indices = np.array(list(product(*(range(len(group)) for group in arr))))
    num_rows = len(cartesian_indices)
    stage = f"descriptors.cartesian.{info or 'values'}"
    emit_event(
        reporter,
        "progress_start",
        stage,
        f"Computing cartesian product of {info}...",
        total=num_rows,
        payload={"info": info, "num_rows": num_rows},
    )

    if data_type == object:
        result = np.zeros((num_rows, len(arr)), dtype=data_type)
    else:
        num_cols = sum(len(sub_arr[0]) for sub_arr in arr)
        result = np.zeros((num_rows, num_cols), dtype=data_type)

    if progress_level == 2:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TimeRemainingColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Computing cartesian product of {info}...", total=num_rows)
            _fill_cartesian_product(result, arr, cartesian_indices, data_type, progress, task, reporter, stage, num_rows)
            progress.update(task, completed=num_rows)
    else:
        _fill_cartesian_product(result, arr, cartesian_indices, data_type, reporter=reporter, stage=stage, total=num_rows)

    emit_event(
        reporter,
        "progress_end",
        stage,
        f"Computed cartesian product of {info}",
        current=num_rows,
        total=num_rows,
        payload={"info": info, "num_rows": num_rows},
    )

    return result


def _fill_cartesian_product(
    result: np.ndarray,
    arr: Sequence[Sequence[Any] | np.ndarray],
    cartesian_indices: np.ndarray,
    data_type: type,
    progress: Progress | None = None,
    task: int | None = None,
    reporter: ReporterLike = None,
    stage: str = "descriptors.cartesian",
    total: int | None = None,
) -> None:
    reporter = coerce_reporter(reporter)
    total = len(cartesian_indices) if total is None else total
    report_interval = max(1, total // 100)

    def report(row_idx: int) -> None:
        current = row_idx + 1
        if current == total or current % report_interval == 0:
            emit_event(
                reporter,
                "progress_update",
                stage,
                "Computed cartesian product rows",
                current=current,
                total=total,
            )

    if data_type == object:
        for row_idx, indices in enumerate(cartesian_indices):
            for i, j in enumerate(indices):
                result[row_idx, i] = arr[i][j]
            if progress is not None and task is not None:
                progress.update(task, advance=1)
            report(row_idx)
    else:
        for row_idx, indices in enumerate(cartesian_indices):
            col_idx = 0
            for i, j in enumerate(indices):
                inner_arr = arr[i][j]
                result[row_idx, col_idx : col_idx + len(inner_arr)] = inner_arr
                col_idx += len(inner_arr)
            if progress is not None and task is not None:
                progress.update(task, advance=1)
            report(row_idx)


def _identity_width(table):
    """Width of a categorical identity block, optionally followed by descriptors."""
    values = np.asarray(table)
    n, width = values.shape
    if not n or width < n:
        return 0
    for candidate in (values, values[:, :n]):
        if (np.all((candidate == 0) | (candidate == 1))
                and np.all(candidate.sum(axis=1) == 1) and np.all(candidate.sum(axis=0) <= 1)):
            return candidate.shape[1]
    return 0


def refine_desc_dict(
    desc_dict: dict[str, pd.DataFrame],
    condition_types: Sequence[str],
    refine_desc: str,
    reporter: ReporterLike = None,
) -> dict[str, pd.DataFrame]:
    """Apply descriptor column filtering once so candidates and training data share columns."""
    identity = {key: _identity_width(desc_dict[key]) for key in condition_types}
    if any(identity.values()):
        continuous = {key: desc_dict[key].iloc[:, width:] for key, width in identity.items()
                      if width < desc_dict[key].shape[1]}
        refined = refine_desc_dict(continuous, list(continuous), refine_desc, reporter) if continuous else {}
        return {key: pd.concat([desc_dict[key].iloc[:, :identity[key]], refined[key]], axis=1)
                if key in refined else desc_dict[key].copy() for key in condition_types}
    reporter = coerce_reporter(reporter)
    refined_desc_dict = {k: desc_dict[k].copy() for k in condition_types}
    desc_arrs = [refined_desc_dict[k].values for k in condition_types]
    desc_columns = [list(refined_desc_dict[k].columns) for k in condition_types]

    if refine_desc != "pass":
        refined_desc_arrs = []

        if refine_desc == "auto_select":
            console.print("Using 'auto_select' to refine descriptors...")
            emit_event(reporter, "message", "descriptors.refine", "Using 'auto_select' to refine descriptors")
            valid_groups = []
            total_original_dims = 0

            for i, (desc_arr, f_type) in enumerate(zip(desc_arrs, condition_types)):
                df = pd.DataFrame(desc_arr, index=refined_desc_dict[f_type].index, columns=refined_desc_dict[f_type].columns)
                df = df.loc[:, df.nunique(dropna=False) > 1]
                corr_matrix = df.corr().abs()
                valid_groups.append({"idx": i, "df": df, "corr": corr_matrix, "f_type": f_type})
                total_original_dims += df.shape[1]
            if total_original_dims <= MAX_TOTAL_DIMS:
                console.print(f"Total dimensions ({total_original_dims}) is within the limit. No reduction needed.")
                emit_event(
                    reporter,
                    "message",
                    "descriptors.refine",
                    f"Total dimensions ({total_original_dims}) is within the limit. No reduction needed.",
                    payload={"total_dimensions": total_original_dims},
                )
                desc_arrs = [group["df"].values for group in valid_groups]
                desc_columns = [list(group["df"].columns) for group in valid_groups]
            else:
                current_threshold = 0.95
                final_keep_indices = {}
                while current_threshold >= MIN_THRESHOLD:
                    total_dims_at_threshold = 0
                    temp_keep_indices = {}
                    for group in valid_groups:
                        corr_matrix = group["corr"]
                        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                        to_drop = [column for column in upper.columns if any(upper[column] > current_threshold)]

                        all_cols = list(group["df"].columns)
                        keep = [c for c in all_cols if c not in to_drop]

                        temp_keep_indices[group["idx"]] = keep
                        total_dims_at_threshold += len(keep)
                    if total_dims_at_threshold <= MAX_TOTAL_DIMS:
                        console.print(f"Threshold found: {current_threshold:.2f}, Total dimensions: {total_dims_at_threshold}")
                        emit_event(
                            reporter,
                            "message",
                            "descriptors.refine",
                            f"Threshold found: {current_threshold:.2f}, Total dimensions: {total_dims_at_threshold}",
                            payload={"threshold": current_threshold, "total_dimensions": total_dims_at_threshold},
                        )
                        final_keep_indices = temp_keep_indices
                        break

                    current_threshold -= EVAL_STEP
                else:
                    console.print(
                        f"Warning: Could not reach {MAX_TOTAL_DIMS} even at threshold {MIN_THRESHOLD}. Using current best.", style="yellow"
                    )
                    emit_event(
                        reporter,
                        "message",
                        "descriptors.refine",
                        f"Could not reach {MAX_TOTAL_DIMS} even at threshold {MIN_THRESHOLD}. Using current best.",
                        level="warning",
                        payload={"max_total_dimensions": MAX_TOTAL_DIMS, "min_threshold": MIN_THRESHOLD},
                    )
                    final_keep_indices = temp_keep_indices
                refined_desc_arrs = []
                refined_columns: list[list[Any]] = []
                for i, desc_arr in enumerate(desc_arrs):
                    if desc_arr.size == 0:
                        refined_desc_arrs.append(desc_arr)
                        refined_columns.append([])
                    elif i in final_keep_indices:
                        keep_idx = final_keep_indices[i]
                        group = next(group for group in valid_groups if group["idx"] == i)
                        refined_desc_arrs.append(group["df"].loc[:, keep_idx].values)
                        refined_columns.append(keep_idx)
                    else:
                        refined_desc_arrs.append(desc_arr)
                        refined_columns.append(desc_columns[i])
                desc_arrs = refined_desc_arrs
                desc_columns = refined_columns
        elif refine_desc.startswith("filter_"):
            try:
                threshold = float(refine_desc.split("_")[1])
                console.print(f"Using '{refine_desc}' to filter descriptors with correlation > {threshold}...")
                emit_event(
                    reporter,
                    "message",
                    "descriptors.refine",
                    f"Using '{refine_desc}' to filter descriptors with correlation > {threshold}",
                    payload={"refine_desc": refine_desc, "threshold": threshold},
                )
            except (ValueError, IndexError):
                console.print(f"[red]Error:[/red] Invalid filter format '{refine_desc}'. Expected 'filter_x.x'. Skipping refinement.")
                emit_event(
                    reporter,
                    "message",
                    "descriptors.refine",
                    f"Invalid filter format '{refine_desc}'. Expected 'filter_x.x'. Skipping refinement.",
                    level="error",
                    payload={"refine_desc": refine_desc},
                )
                threshold = -1
            if threshold > 0:
                filtered_columns: list[list[Any]] = []
                for desc_arr, columns in zip(desc_arrs, desc_columns):
                    if desc_arr.size == 0:
                        refined_desc_arrs.append(desc_arr)
                        filtered_columns.append([])
                        continue

                    df = pd.DataFrame(desc_arr, columns=columns)
                    corr_matrix = df.corr().abs()
                    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

                    to_drop = {column for column in upper.columns if any(upper[column] > threshold)}

                    refined_group = df.drop(columns=to_drop).values
                    refined_desc_arrs.append(refined_group)
                    filtered_columns.append([column for column in columns if column not in to_drop])

                desc_arrs = refined_desc_arrs
                desc_columns = filtered_columns
        elif refine_desc == "none":
            console.print("No descriptor refinement applied.")
            emit_event(reporter, "message", "descriptors.refine", "No descriptor refinement applied.")
        else:
            console.print(f"[red]Error:[/red] Unknown refine_desc option '{refine_desc}'. No refinement applied.")
            emit_event(
                reporter,
                "message",
                "descriptors.refine",
                f"Unknown refine_desc option '{refine_desc}'. No refinement applied.",
                level="error",
                payload={"refine_desc": refine_desc},
            )
            raise Exception(f"Unknown refine_desc option: {refine_desc}")

    for condition_type, desc_arr, columns in zip(condition_types, desc_arrs, desc_columns):
        refined_desc_dict[condition_type] = pd.DataFrame(desc_arr, index=desc_dict[condition_type].index, columns=columns)

    return refined_desc_dict


def normalize_desc_dict(
    desc_dict: dict[str, pd.DataFrame],
    condition_dict: dict[str, Sequence[Any]],
    condition_types: Sequence[str],
    desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
) -> dict[str, pd.DataFrame]:
    """Normalize each reagent descriptor block using the known candidate space."""
    normalized_desc_dict: dict[str, pd.DataFrame] = {}
    for condition_type in condition_types:
        desc_df = desc_dict[condition_type]
        candidate_df = desc_df.loc[list(condition_dict[condition_type])]

        match desc_normalize:
            case "minmax":
                scaler = MinMaxScaler()
            case "zscore":
                width = _identity_width(desc_df)
                result = desc_df.copy()
                if width < desc_df.shape[1]:
                    scaler = StandardScaler().fit(candidate_df.iloc[:, width:].to_numpy())
                    continuous = pd.DataFrame(scaler.transform(desc_df.iloc[:, width:].to_numpy()),
                                              index=desc_df.index, columns=desc_df.columns[width:])
                    result = pd.concat([desc_df.iloc[:, :width], continuous], axis=1)
                normalized_desc_dict[condition_type] = result
                continue
            case "l2":
                scaler = Normalizer(norm="l2")
            case "none":
                normalized_desc_dict[condition_type] = desc_df.copy()
                continue
            case _:
                raise ValueError(f"Unknown normalization method: {desc_normalize}")

        scaler.fit(candidate_df.values)
        normalized_desc_dict[condition_type] = pd.DataFrame(
            scaler.transform(desc_df.values),
            index=desc_df.index,
            columns=desc_df.columns,
        )
    return normalized_desc_dict


def array_process(
    desc_dict: dict[str, pd.DataFrame],
    condition_dict: dict[str, Sequence[Any]],
    condition_types: Sequence[str],
    refine_desc: str,
    progress_level: int = 2,
    reporter: ReporterLike = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process arrays including descriptor filtering, normalization, and cartesian product.
    Args:
        desc_dict: Descriptor dictionary, keys are condition types, values are DataFrames containing descriptors.
        condition_dict: Condition dictionary, keys are condition types, values are sample name lists for that type.
        condition_types: List of condition type names.
        refine_desc: Descriptor filtering method ('none', 'auto_select', 'filter_0.9', etc.).
    Returns:
        Tuple[np.ndarray, np.ndarray]: (name_array, descriptor_array)
    """
    reporter = coerce_reporter(reporter)
    refined_desc_dict = refine_desc_dict(desc_dict, condition_types, refine_desc, reporter=reporter)
    desc_arrs = [refined_desc_dict[k].loc[condition_dict[k]].values for k in condition_types]
    name_arrs = [list(condition_dict[k]) for k in condition_types]

    # This is the only place candidate combinations are materialized; keep names
    # and descriptor vectors in identical Cartesian-product order.
    final_total_dims = sum(arr.shape[1] for arr in desc_arrs if arr.size > 0)
    console.print(f"Final total descriptor dimension: [bold cyan]{final_total_dims}[/bold cyan]")
    emit_event(
        reporter,
        "message",
        "descriptors",
        f"Final total descriptor dimension: {final_total_dims}",
        payload={"final_total_dimensions": final_total_dims},
    )
    total_desc_arr = cartesian_product_3d(
        desc_arrs,
        data_type=float,
        info="descriptors",
        progress_level=progress_level,
        reporter=reporter,
    )
    total_name_arr = cartesian_product_3d(
        name_arrs,
        data_type=object,
        info="names",
        progress_level=progress_level,
        reporter=reporter,
    )

    if len(total_desc_arr) > 0:
        console.print(f"Generated [bold]{len(total_desc_arr):,}[/bold] total combinations", style="green")
        emit_event(
            reporter,
            "message",
            "descriptors",
            f"Generated {len(total_desc_arr):,} total combinations",
            level="success",
            payload={"num_combinations": len(total_desc_arr)},
        )
    else:
        console.print(
            "[yellow]Warning:[/yellow] No combinations were generated. Check input conditions.",
        )
        emit_event(
            reporter,
            "message",
            "descriptors",
            "No combinations were generated. Check input conditions.",
            level="warning",
        )

    return total_name_arr, total_desc_arr


def reaction_list_to_descriptor_array(
    rxn_info: pd.DataFrame,
    desc_dict: dict[str, pd.DataFrame],
    condition_types: Sequence[str],
) -> np.ndarray:
    """Build descriptor rows directly from reaction names."""
    condition_types = list(condition_types)
    desc_rows = []
    for _, row in rxn_info[condition_types].iterrows():
        desc_rows.append(np.concatenate([desc_dict[condition_type].loc[row[condition_type]].values for condition_type in condition_types]))
    return np.asarray(desc_rows, dtype=float)


def array_standardization(
    total_desc_arr: np.ndarray,
    desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
) -> np.ndarray:
    """Standardize array by fitting scaler on the full known array.

    Args:
        total_desc_arr: Full descriptor array (2D)
        desc_normalize: Normalization method

    Returns:
        Standardized array for all reactions
    """
    match desc_normalize:
        case "minmax":
            scaler = MinMaxScaler()
        case "zscore":
            scaler = StandardScaler()
        case "l2":
            scaler = Normalizer(norm="l2")
        case "none":
            return total_desc_arr.copy()
        case _:
            raise ValueError(f"Unknown normalization method: {desc_normalize}")

    if total_desc_arr.ndim != 2 or total_desc_arr.size == 0:
        raise ValueError("total_desc_arr must be a non-empty 2D array")
    scaler.fit(total_desc_arr)
    return scaler.transform(total_desc_arr)
