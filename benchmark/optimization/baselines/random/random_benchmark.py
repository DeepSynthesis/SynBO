"""Random benchmark helpers for HTE datasets.

Dataset-specific scripts in this directory only define a ``DatasetConfig`` and
call ``demo_multiple_configs``. The core runner writes both aggregate files and
per-round result CSVs directly under ``results/``, so no split step is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    dataset: str
    desc_columns: list[str]
    desc_suffix: str | list[str]
    objectives: list[str]
    objective_modes: list[str]
    budget: int
    batch_size: int
    drop_columns: tuple[str, ...] = ()
    descriptor_include: tuple[str, ...] = ("number",)


def resolve_desc_suffixes(desc_columns: list[str], desc_suffix: str | list[str]) -> dict[str, str]:
    """Map each descriptor column to its descriptor filename suffix."""
    if isinstance(desc_suffix, str):
        return {col: desc_suffix for col in desc_columns}

    if len(desc_suffix) != len(desc_columns):
        raise ValueError(
            "desc_suffix must be a string or have the same length as desc_columns: "
            f"{len(desc_suffix)} suffixes for {len(desc_columns)} descriptor columns."
        )
    return dict(zip(desc_columns, desc_suffix))


def descriptor_filename(column: str, suffix: str) -> str:
    """Return the descriptor filename for columns with optional suffixes."""
    return f"{column}_{suffix}.csv" if suffix else f"{column}.csv"


def generate_desc_file(
    df_ground: pd.DataFrame,
    desc_dfs: dict[str, pd.DataFrame],
    desc_columns: Iterable[str],
    include: tuple[str, ...] = ("number",),
) -> pd.DataFrame:
    """Merge descriptor files with the ground-truth dataframe."""
    res_df = df_ground.copy()
    for col in [c for c in desc_columns if c in res_df.columns]:
        desc_table = desc_dfs[col].select_dtypes(include=list(include)).copy()
        desc_table = desc_table.loc[:, desc_table.nunique(dropna=False) > 1]
        desc_table.columns = [f"{col}_{name}_{i + 1}" for i, name in enumerate(desc_table.columns)]
        res_df = res_df.merge(desc_table, left_on=col, right_index=True, how="left")
        res_df.drop([col], axis=1, inplace=True)
    return res_df


def resolve_start_indices(
    start_positions: list[int] | None,
    index_values: np.ndarray,
    batch_size: int,
) -> list[int]:
    """Convert zero-based start positions from start_point.json to index values."""
    if not start_positions:
        return []

    parsed_positions = [int(position) for position in start_positions]
    duplicate_positions = sorted({position for position in parsed_positions if parsed_positions.count(position) > 1})
    if duplicate_positions:
        raise ValueError(f"Duplicate start positions are not allowed: {duplicate_positions}")

    invalid_positions = [position for position in parsed_positions if position < 0 or position >= len(index_values)]
    if invalid_positions:
        raise ValueError(f"Start positions are outside the dataset: {invalid_positions}")

    return [int(index_values[position]) for position in parsed_positions[:batch_size]]


def run_random_round(
    df_ground: pd.DataFrame,
    index_column: str,
    objectives: list[str],
    objective_modes: list[str],
    budget: int,
    batch_size: int,
    seed: int,
    start_indices: list[int] | None,
) -> pd.DataFrame:
    """Run one random-sampling benchmark round in memory."""
    np.random.seed(seed)

    df_lookup = df_ground.set_index(index_column)
    index_values = df_ground[index_column].astype(int).to_numpy()
    selected: set[int] = set()
    best_values = [float("-inf") if mode == "max" else float("inf") for mode in objective_modes]
    result_rows: list[dict] = []
    steps = int(budget / batch_size)

    def update_best(current: float, new_value: float, mode: str) -> float:
        if pd.isna(new_value):
            return current
        return max(current, new_value) if mode == "max" else min(current, new_value)

    def record_batch(batch: int, batch_indices: list[int]) -> None:
        nonlocal best_values

        selected.update(batch_indices)
        selected_count = len(selected)

        for sample_index in batch_indices:
            row = df_lookup.loc[sample_index]
            for i, obj in enumerate(objectives):
                best_values[i] = update_best(best_values[i], row[obj], objective_modes[i])

        for sample_index in batch_indices:
            row = df_lookup.loc[sample_index]
            result = {
                "batch": batch,
                "step": batch,
                "init_method": "random_with_start_points",
                "init_sample": seed,
                "batch_size": len(batch_indices),
                "n_experiments": selected_count,
                "sample_index": int(sample_index),
            }
            for obj in objectives:
                result[obj] = float(row[obj])
            for obj, best_value in zip(objectives, best_values):
                result[f"{obj}_best"] = float(best_value)
            result_rows.append(result)

    valid_start_indices = resolve_start_indices(start_indices, index_values, batch_size)
    for batch in range(steps):
        if batch == 0 and valid_start_indices:
            batch_indices = valid_start_indices[:batch_size]
            if len(batch_indices) < batch_size:
                available_indices = np.array([idx for idx in index_values if idx not in selected and idx not in batch_indices])
                extra_indices = np.random.choice(
                    available_indices,
                    size=batch_size - len(batch_indices),
                    replace=False,
                )
                batch_indices.extend(int(idx) for idx in extra_indices)
        else:
            available_indices = np.array([idx for idx in index_values if idx not in selected])
            if len(available_indices) < batch_size:
                raise RuntimeError("Not enough untested candidates remain for the requested random batch.")
            batch_indices = [int(idx) for idx in np.random.choice(available_indices, size=batch_size, replace=False)]

        record_batch(batch, batch_indices)

    return pd.DataFrame(result_rows)


def make_round_export(df_round: pd.DataFrame, df_exp: pd.DataFrame, index_column: str) -> pd.DataFrame:
    """Create split-style per-round output directly from the sampled indices."""
    round_export = df_round[["batch", "sample_index"]].copy()
    lookup = df_exp.drop_duplicates(index_column).set_index(index_column)
    for column in df_exp.columns:
        if column == index_column:
            continue
        round_export[column] = round_export["sample_index"].map(lookup[column])
    return round_export


def ensure_index_column(df_exp: pd.DataFrame, index_column: str = "index") -> pd.DataFrame:
    """Return a frame with a unique integer candidate index.

    Most reaction datasets already provide ``index``. Other finite-space
    benchmarks, such as GB1, identify candidates with strings instead. Their
    start-point files still store zero-based row positions, so an explicit row
    index gives all comparison methods the same lookup convention.
    """
    result = df_exp.copy()
    if index_column not in result.columns:
        result.insert(0, index_column, np.arange(len(result), dtype=int))
    if result[index_column].isna().any() or result[index_column].duplicated().any():
        raise ValueError(f"{index_column!r} must contain unique, non-null candidate identifiers")
    try:
        result[index_column] = result[index_column].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{index_column!r} must be integer-convertible") from exc
    return result


def demo_multiple_configs(config: DatasetConfig, num_seeds: int = 50) -> None:
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    base_dir = Path(__file__).parent
    dataset_path = base_dir / Path(f"../../datasets/{config.dataset}")
    df_exp = pd.read_csv(dataset_path)
    if config.drop_columns:
        df_exp = df_exp.drop(columns=[c for c in config.drop_columns if c in df_exp.columns])
    df_exp = ensure_index_column(df_exp)

    desc_file = dataset_path.parent / "descriptors"
    desc_suffixes = resolve_desc_suffixes(config.desc_columns, config.desc_suffix)
    desc_dfs = {
        col: pd.read_csv(desc_file / descriptor_filename(col, suffix), index_col=0)
        for col, suffix in desc_suffixes.items()
    }
    df_ground = generate_desc_file(
        df_exp,
        desc_dfs,
        config.desc_columns,
        include=config.descriptor_include,
    )

    index_column = "index"
    start_point_path = dataset_path.parent / "start_point.json"
    with open(start_point_path, "r") as f:
        start_points = json.load(f)

    steps = int(config.budget / config.batch_size)
    label_benchmark = f"Random_for_{dataset_path.name}"
    print(f"Random Benchmark with {num_seeds} Random Seeds")
    print(f"Dataset: {config.dataset}")
    print(f"Budget: {config.budget} experiments ({steps} steps x {config.batch_size} batch size)")
    print(f"Objectives: {config.objectives}")

    all_results = []
    results_dir = base_dir / "results"
    round_dir = results_dir / dataset_path.stem
    results_dir.mkdir(exist_ok=True)
    round_dir.mkdir(exist_ok=True)

    for round_id in range(1, num_seeds + 1):
        seed = round_id
        start_key = f"round{round_id}"
        start_indices = start_points.get(start_key)

        print(f"\n[Round {round_id}/{num_seeds}] Seed = {seed}")
        if start_indices is not None:
            print(f"Using start indices from {start_key}: {start_indices}")
        else:
            print(f"Warning: No start indices found for {start_key}, using random initialization")

        df_round = run_random_round(
            df_ground=df_ground,
            index_column=index_column,
            objectives=config.objectives,
            objective_modes=config.objective_modes,
            budget=config.budget,
            batch_size=config.batch_size,
            seed=seed,
            start_indices=start_indices,
        )
        df_round["round_id"] = round_id
        df_round["seed"] = seed
        all_results.append(df_round)

        round_export = make_round_export(df_round, df_exp, index_column)
        round_export.to_csv(round_dir / f"round_{round_id - 1}.csv", index=False)

        final = df_round.iloc[-1]
        best_summary = ", ".join(f"{obj}_best={final[f'{obj}_best']:.2f}" for obj in config.objectives)
        print(f"  Final: {best_summary}")

    end_time = time.time()
    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_time = end_time - start_time

    if all_results:
        df_merged = pd.concat(all_results, ignore_index=True)
        all_results_filename = results_dir / f"all_results_{label_benchmark}"
        merged_filename = results_dir / f"merged_{label_benchmark}"
        df_merged.to_csv(all_results_filename, index=False)
        df_merged.to_csv(merged_filename, index=False)

        agg = {f"{obj}_best": ["mean", "std"] for obj in config.objectives}
        agg["n_experiments"] = "mean"
        df_mean = df_merged.groupby("batch").agg(agg).reset_index()
        df_mean.columns = [
            "_".join(part for part in column if part).rstrip("_") if isinstance(column, tuple) else column
            for column in df_mean.columns
        ]
        mean_filename = results_dir / f"mean_{label_benchmark}"
        df_mean.to_csv(mean_filename, index=False)
    else:
        df_merged = pd.DataFrame()
        all_results_filename = None
        merged_filename = None
        mean_filename = None

    timing_filename = results_dir / f"timing_{dataset_path.name.replace('.csv', '')}.txt"
    with open(timing_filename, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Random Benchmark Timing Information\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Dataset: {config.dataset}\n")
        f.write(f"Number of seeds: {num_seeds}\n")
        f.write(f"Budget per seed: {config.budget} experiments\n")
        f.write(f"Total experiments: {num_seeds * config.budget}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Objectives: {config.objectives}\n")
        f.write(f"Objective modes: {config.objective_modes}\n")
        f.write(f"Start points loaded from: {start_point_path}\n\n")
        f.write("-" * 80 + "\n")
        f.write("Timing Information:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Start time: {start_datetime}\n")
        f.write(f"End time: {end_datetime}\n")
        f.write(f"Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)\n")
        f.write(f"Average time per seed: {total_time / num_seeds:.2f} seconds\n\n")
        if not df_merged.empty:
            f.write("-" * 80 + "\n")
            f.write("Performance Summary:\n")
            f.write("-" * 80 + "\n")
            grouped = df_merged.groupby("round_id")
            for obj in config.objectives:
                final_values = grouped[f"{obj}_best"].last()
                f.write(f"Final {obj}_best: Mean={final_values.mean():.2f}, Std={final_values.std():.2f}\n")
        f.write("\n" + "=" * 80 + "\n")

    print("\nBenchmark completed successfully!")
    print(f"  Round results: {round_dir}")
    print(f"  All results: {all_results_filename}")
    print(f"  Merged results: {merged_filename}")
    print(f"  Mean results: {mean_filename}")
    print(f"  Timing info: {timing_filename}")
    print(f"  Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
