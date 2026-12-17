"""Shared EDBO+ benchmark helpers for HTE datasets."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

import pandas as pd
from tqdm.auto import tqdm

_BASE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BASE_DIR.parents[3]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_BASE_DIR))

from benchmark.optimization.baselines.edboplus.edbo.plus.benchmark.multiobjective_benchmark import Benchmark


@dataclass(frozen=True)
class DatasetConfig:
    dataset: str
    desc_columns: list[str]
    desc_suffix: str | list[str | None] | None
    objectives: list[str]
    objective_modes: list[str]
    budget: int
    batch_size: int
    index_column: str = "index"
    objective_thresholds: list[float | None] | None = None
    descriptor_include: tuple[str, ...] = ("number",)
    drop_columns: tuple[str, ...] = ()
    exclude_feature_columns: tuple[str, ...] = ()
    fill_descriptor_na: float | None = None
    acquisition: str = "EHVI"
    sampling: str = "with_index"
    fallback_sampling: str = "cvtsampling"


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def resolve_desc_suffixes(
    desc_columns: list[str],
    desc_suffix: str | list[str | None] | None,
) -> dict[str, str | None]:
    """Map each descriptor column to its descriptor filename suffix."""
    if isinstance(desc_suffix, str) or desc_suffix is None:
        return {col: desc_suffix for col in desc_columns}

    if len(desc_suffix) != len(desc_columns):
        raise ValueError(
            "desc_suffix must be a string, None, or have the same length as "
            f"desc_columns: {len(desc_suffix)} suffixes for "
            f"{len(desc_columns)} descriptor columns."
        )
    return dict(zip(desc_columns, desc_suffix))


def descriptor_filename(column: str, suffix: str | None) -> str:
    if suffix is None:
        return f"{column}.csv"
    return f"{column}_{suffix}.csv" if suffix else f"{column}.csv"


def generate_desc_file(
    df_ground: pd.DataFrame,
    desc_dfs: dict[str, pd.DataFrame],
    desc_columns: list[str],
    include: tuple[str, ...],
    fill_na: float | None = None,
) -> pd.DataFrame:
    res_df = df_ground.copy()
    for col in [name for name in desc_columns if name in res_df.columns]:
        desc_table = desc_dfs[col].select_dtypes(include=list(include)).copy()
        if fill_na is not None:
            desc_table = desc_table.fillna(fill_na)
        desc_table = desc_table.loc[:, desc_table.nunique(dropna=False) > 1]
        desc_table.columns = [f"{col}_{name}_{i + 1}" for i, name in enumerate(desc_table.columns)]
        res_df = res_df.merge(desc_table, left_on=col, right_index=True, how="left")
        res_df.drop([col], axis=1, inplace=True)
    return res_df


def build_feature_columns(df_ground: pd.DataFrame, config: DatasetConfig) -> list[str]:
    excluded = {config.index_column, *config.objectives, *config.exclude_feature_columns}
    return [col for col in df_ground.columns if col not in excluded]


def summarize_mean_results(df_merged: pd.DataFrame, objectives: list[str]) -> pd.DataFrame:
    agg = {"hypervolume completed (%)": ["mean", "std"], "n_experiments": "mean"}
    for obj in objectives:
        agg[f"{obj}_best"] = "mean"
    df_mean = df_merged.groupby("step").agg(agg).reset_index()
    mean_columns = ["step", "hv_mean", "hv_std", "n_experiments_mean"]
    mean_columns.extend([f"{obj}_best_mean" for obj in objectives])
    df_mean.columns = mean_columns
    return df_mean


def demo_multiple_configs(config: DatasetConfig, num_seeds: int = 50) -> None:
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    base_dir = Path(__file__).parent
    dataset_path = base_dir / Path(f"../../datasets/{config.dataset}")
    df_exp = pd.read_csv(dataset_path)
    if config.drop_columns:
        df_exp = df_exp.drop(columns=[col for col in config.drop_columns if col in df_exp.columns])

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
        fill_na=config.fill_descriptor_na,
    )

    columns_regression = build_feature_columns(df_ground, config)
    if df_ground[columns_regression].isna().any().any():
        missing_cols = df_ground[columns_regression].columns[df_ground[columns_regression].isna().any()].tolist()
        raise ValueError(f"NaN values remain in regression features: {missing_cols}")

    objective_thresholds = config.objective_thresholds
    if objective_thresholds is None:
        objective_thresholds = [None] * len(config.objectives)

    steps = int(config.budget / config.batch_size)
    run_config = {"batch": config.batch_size, "acq": config.acquisition, "sampling": config.sampling, "steps": steps}
    label_benchmark = f"EDBOplus_for_{dataset_path.name}"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    start_point_path = dataset_path.parent / "start_point.json"
    with open(start_point_path, "r", encoding="utf-8") as f:
        start_points = json.load(f)

    print(f"EDBO+ Benchmark with {num_seeds} Random Seeds")
    print(f"Dataset: {config.dataset}")
    print(f"Budget: {config.budget} experiments ({steps} steps x {config.batch_size} batch size)")
    print(f"Acquisition function: {config.acquisition}")
    print(f"Sampling method: {config.sampling}")
    print(f"Number of seeds: {num_seeds}")
    print(f"Feature columns: {len(columns_regression)}")

    all_results = []
    with working_directory(base_dir):
        for round_id in tqdm(range(1, num_seeds + 1), desc="EDBO+ rounds", unit="round"):
            seed = round_id
            tqdm.write(f"[Round {round_id}/{num_seeds}] Seed = {seed}")

            for filename in [label_benchmark, f"pred_{label_benchmark}", f"results_{label_benchmark}"]:
                if os.path.exists(filename):
                    os.remove(filename)

            df_init = df_ground.copy()
            df_init = df_init.drop(columns=config.objectives)
            df_init.to_csv(label_benchmark, index=False)
            tqdm.write("Initialized benchmark file with features only (will use 'with_index' initialization)")

            start_key = f"round{round_id}"
            run_sampling = run_config["sampling"]
            start_indices = start_points.get(start_key)
            if start_indices is not None:
                start_indices = start_indices[: config.batch_size]
                tqdm.write(f"Using start indices from {start_key}: {start_indices}")
            else:
                tqdm.write(f"Notice: No start indices found for {start_key}, using random initialization")
                run_sampling = config.fallback_sampling

            bench = Benchmark(
                df_ground=df_ground,
                index_column=config.index_column,
                objective_names=config.objectives,
                objective_modes=config.objective_modes,
                objective_thresholds=objective_thresholds,
                features_regression=columns_regression,
                filename=label_benchmark,
                filename_results=f"results_{label_benchmark}",
                acquisition_function=config.acquisition,
            )

            bench.run(
                steps=run_config["steps"],
                batch=run_config["batch"],
                seed=seed,
                plot_ground=False,
                plot_predictions=False,
                plot_train=False,
                init_method=run_sampling,
                init_indices=start_indices,
            )

            results_path = f"results_{label_benchmark}"
            if os.path.exists(results_path):
                df_round = pd.read_csv(results_path)
                df_round["round_id"] = round_id
                df_round["seed"] = seed
                all_results.append(df_round)
                final_hv = df_round.iloc[-1]["hypervolume completed (%)"]
                tqdm.write(f"  Final hypervolume: {final_hv:.2f}%")
                os.remove(results_path)

            for filename in [label_benchmark, f"pred_{label_benchmark}"]:
                if os.path.exists(filename):
                    os.remove(filename)

    end_time = time.time()
    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_time = end_time - start_time

    merged_filename = None
    mean_filename = None
    final_hvs = pd.Series(dtype=float)
    if all_results:
        df_merged = pd.concat(all_results, ignore_index=True)
        merged_filename = results_dir / f"merged_{label_benchmark}"
        df_merged.to_csv(merged_filename, index=False)
        print(f"Merged results saved to: {merged_filename}")

        final_hvs = df_merged.groupby("round_id")["hypervolume completed (%)"].last()
        print(f"\nSummary Statistics ({num_seeds} rounds):")
        print("-" * 80)
        print("Final Hypervolume (%):")
        print(f"  Mean: {final_hvs.mean():.2f}%")
        print(f"  Std:  {final_hvs.std():.2f}%")
        print(f"  Min:  {final_hvs.min():.2f}%")
        print(f"  Max:  {final_hvs.max():.2f}%")

        df_mean = summarize_mean_results(df_merged, config.objectives)
        mean_filename = results_dir / f"mean_{label_benchmark}"
        df_mean.to_csv(mean_filename, index=False)
        print(f"Mean results saved to: {mean_filename}")

    timing_filename = results_dir / f"timing_{dataset_path.name.replace('.csv', '')}.txt"
    with open(timing_filename, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("EDBO+ Benchmark Timing Information\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Dataset: {config.dataset}\n")
        f.write(f"Number of seeds: {num_seeds}\n")
        f.write(f"Budget per seed: {config.budget} experiments\n")
        f.write(f"Total experiments: {num_seeds * config.budget}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Objectives: {config.objectives}\n")
        f.write(f"Objective modes: {config.objective_modes}\n")
        f.write(f"Acquisition function: {config.acquisition}\n")
        f.write(f"Sampling method: {config.sampling}\n")
        f.write(f"Start points loaded from: {start_point_path}\n\n")
        f.write("-" * 80 + "\n")
        f.write("Timing Information:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Start time: {start_datetime}\n")
        f.write(f"End time: {end_datetime}\n")
        f.write(f"Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)\n")
        f.write(f"Average time per seed: {total_time / num_seeds:.2f} seconds\n\n")

        if not final_hvs.empty:
            f.write("-" * 80 + "\n")
            f.write("Performance Summary:\n")
            f.write("-" * 80 + "\n")
            f.write("Final Hypervolume (%):\n")
            f.write(f"  Mean: {final_hvs.mean():.2f}%\n")
            f.write(f"  Std:  {final_hvs.std():.2f}%\n")
            f.write(f"  Min:  {final_hvs.min():.2f}%\n")
            f.write(f"  Max:  {final_hvs.max():.2f}%\n\n")

            f.write("-" * 80 + "\n")
            f.write("Performance per Round:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Round':<8} {'Seed':<8} {'Final HV (%)':<15} {'Time Est (s)':<15}\n")
            f.write("-" * 80 + "\n")
            avg_time_per_step = total_time / (num_seeds * steps)
            for round_id in range(1, num_seeds + 1):
                hv = final_hvs[round_id]
                f.write(f"{round_id:<8} {round_id:<8} {hv:<15.2f} {avg_time_per_step * steps:<15.2f}\n")

        f.write("\n" + "=" * 80 + "\n")

    print("\nBenchmark completed successfully!")
    print(f"  Merged results: {merged_filename}")
    print(f"  Mean results: {mean_filename}")
    print(f"  Timing info: {timing_filename}")
    print(f"  Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
