"""Greedy pure-exploitation benchmark helpers for HTE datasets.

Dataset-specific scripts in this directory only define a ``DatasetConfig`` and
call ``demo_multiple_configs``. The runner mirrors the random baseline output
layout. After the shared initial design, SynBO's standard GP surrogate is fitted
only to measured objectives and the candidates with the best predicted utility
are selected. Ground-truth objectives of untested candidates are never passed
to the selection policy.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import gpytorch
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.sg_model import GPSurrogateModel

RANDOM_DIR = Path(__file__).resolve().parents[1] / "random"
sys.path.insert(0, str(RANDOM_DIR))

from random_benchmark import (  # noqa: E402
    DatasetConfig,
    descriptor_filename,
    ensure_index_column,
    generate_desc_file,
    make_round_export,
    resolve_desc_suffixes,
    resolve_start_indices,
)


def prepare_feature_frame(
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
    exclude_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Encode known candidate features without using any objective values."""
    excluded = set(exclude_columns)
    if feature_columns is None:
        features = frame.drop(columns=[column for column in excluded if column in frame.columns])
        features = features.select_dtypes(include=[np.number])
    else:
        missing = [column for column in feature_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        features = pd.get_dummies(frame[feature_columns], dummy_na=True, dtype=float)

    if features.shape[1] == 0:
        raise ValueError("Greedy selection requires at least one known candidate feature")

    features = features.replace([np.inf, -np.inf], np.nan).astype(float)
    medians = features.median(axis=0).fillna(0.0)
    features = features.fillna(medians)
    # Preserve the native Greedy benchmark's MinMax inputs across the full library.
    return pd.DataFrame(
        MinMaxScaler().fit_transform(features),
        index=features.index,
        columns=features.columns,
    )


def select_predicted_best(
    feature_frame: pd.DataFrame,
    observed_targets: pd.DataFrame,
    candidate_indices: list[int],
    objective_modes: list[str],
    count: int,
    random_state: int,
    model_n_jobs: int = -1,
) -> list[int]:
    """Select a batch using only known features and measured target values.

    ``observed_targets`` must contain only rows whose outcomes have already been
    measured. The policy deliberately has no argument through which unobserved
    ground-truth objectives can enter.

    Reuse SynBO's ``GP`` model, including its kernel, priors, likelihood and
    fitting routine. ``random_state`` is retained for caller compatibility;
    the GP uses SynBO's fixed hyperparameter initialization. ``model_n_jobs``
    sets PyTorch's process-wide CPU thread count (``-1`` uses one thread for
    these small fits); concurrent rounds should use the same setting.
    """
    if len(observed_targets.columns) != len(objective_modes):
        raise ValueError("observed targets and objective_modes must have the same width")
    if len(observed_targets) == 0:
        raise ValueError("At least one observed experiment is required before greedy selection")
    if count > len(candidate_indices):
        raise RuntimeError("Not enough untested candidates remain for the requested greedy batch.")
    if model_n_jobs != -1 and model_n_jobs < 1:
        raise ValueError("model_n_jobs must be -1 or a positive integer")
    if count <= 0:
        return []

    num_threads = max(1, model_n_jobs)
    if torch.get_num_threads() != num_threads:
        torch.set_num_threads(num_threads)

    train_indices = [int(index) for index in observed_targets.index]
    candidate_indices = [int(index) for index in candidate_indices]
    utilities = []
    for objective, mode in zip(observed_targets.columns, objective_modes):
        if mode not in {"max", "min"}:
            raise ValueError(f"Unknown objective mode: {mode}")

        target = pd.to_numeric(observed_targets[objective], errors="coerce")
        valid = target.notna()
        if not valid.any():
            predicted = np.zeros(len(candidate_indices), dtype=float)
        else:
            train_x = torch.tensor(
                feature_frame.loc[np.asarray(train_indices)[valid.to_numpy()]].to_numpy(),
                dtype=torch.double,
            )
            # SynBO standardizes measured targets before fitting its GP.
            train_y = torch.as_tensor(
                StandardScaler().fit_transform(target.loc[valid].to_numpy().reshape(-1, 1)),
                dtype=torch.double,
            )
            model = GPSurrogateModel(num_dims=feature_frame.shape[1], device="cpu")
            model._geometry = LibraryGeometry.from_rows(feature_frame.to_numpy(), (feature_frame.shape[1],))
            model.fit(train_x, train_y)
            # Only posterior means are needed. Chunking bounds memory even for
            # the large GB1 candidate table; do not construct a full covariance.
            means = []
            with torch.no_grad(), gpytorch.settings.skip_posterior_variances():
                for offset in range(0, len(candidate_indices), 2048):
                    candidate_x = torch.tensor(
                        feature_frame.loc[candidate_indices[offset : offset + 2048]].to_numpy(),
                        dtype=torch.double,
                    )
                    means.append(model.model.posterior(candidate_x).mean.squeeze(-1).cpu().numpy())
            predicted = np.concatenate(means)

        oriented = predicted if mode == "max" else -predicted
        utilities.append(pd.Series(oriented).rank(method="average", pct=True).to_numpy())

    scores = np.mean(np.vstack(utilities), axis=0)
    ranking = pd.DataFrame({"candidate": candidate_indices, "score": scores})
    ranking = ranking.sort_values(["score", "candidate"], ascending=[False, True], kind="mergesort")
    return ranking["candidate"].head(count).astype(int).tolist()


def run_greedy_round(
    df_ground: pd.DataFrame,
    index_column: str,
    objectives: list[str],
    objective_modes: list[str],
    budget: int,
    batch_size: int,
    seed: int,
    start_indices: list[int] | None,
    model_n_jobs: int = -1,
) -> pd.DataFrame:
    """Run one model-based greedy benchmark round in memory."""
    df_lookup = df_ground.set_index(index_column)
    index_values = df_ground[index_column].astype(int).to_numpy()
    feature_frame = prepare_feature_frame(
        df_lookup,
        feature_columns=[column for column in df_lookup.columns if column not in objectives],
    )
    selected: set[int] = set()
    best_values = [float("-inf") if mode == "max" else float("inf") for mode in objective_modes]
    result_rows: list[dict] = []
    steps = int(budget / batch_size)

    def update_best(current: float, new_value: float, mode: str) -> float:
        if pd.isna(new_value):
            return current
        return max(current, new_value) if mode == "max" else min(current, new_value)

    rng = np.random.default_rng(seed)

    def next_greedy_indices(excluded: set[int], count: int, batch: int) -> list[int]:
        candidates = [int(index) for index in index_values if int(index) not in excluded]
        observed_targets = df_lookup.loc[sorted(excluded), objectives]
        return select_predicted_best(
            feature_frame=feature_frame,
            observed_targets=observed_targets,
            candidate_indices=candidates,
            objective_modes=objective_modes,
            count=count,
            random_state=seed * 10_000 + batch * 100,
            model_n_jobs=model_n_jobs,
        )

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
                "init_method": "model_greedy_with_start_points",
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
                candidates = [index for index in index_values if index not in batch_indices]
                extras = rng.choice(candidates, size=batch_size - len(batch_indices), replace=False)
                batch_indices.extend(int(index) for index in extras)
        elif batch == 0:
            batch_indices = [int(index) for index in rng.choice(index_values, size=batch_size, replace=False)]
        else:
            batch_indices = next_greedy_indices(selected, batch_size, batch)

        record_batch(batch, batch_indices)

    return pd.DataFrame(result_rows)


def demo_multiple_configs(
    config: DatasetConfig,
    num_seeds: int = 50,
    parallel_rounds: int = 1,
    model_n_jobs: int = -1,
) -> None:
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
    label_benchmark = f"Greedy_for_{dataset_path.name}"
    print(f"Greedy Benchmark with {num_seeds} Start-Point Rounds")
    print(f"Dataset: {config.dataset}")
    print(f"Budget: {config.budget} experiments ({steps} steps x {config.batch_size} batch size)")
    print(f"Objectives: {config.objectives}")
    print("Greedy policy: SynBO GP posterior mean (Matérn-5/2 ARD, pure exploitation)")

    results_dir = base_dir / "results"
    round_dir = results_dir / dataset_path.stem
    results_dir.mkdir(exist_ok=True)
    round_dir.mkdir(exist_ok=True)

    def run_one_round(round_id: int) -> pd.DataFrame:
        seed = round_id
        start_key = f"round{round_id}"
        start_indices = start_points.get(start_key)

        print(f"\n[Round {round_id}/{num_seeds}] Seed = {seed}")
        if start_indices is not None:
            print(f"Using start indices from {start_key}: {start_indices}")
        else:
            print(f"Warning: No start indices found for {start_key}, using seeded random initialization")

        df_round = run_greedy_round(
            df_ground=df_ground,
            index_column=index_column,
            objectives=config.objectives,
            objective_modes=config.objective_modes,
            budget=config.budget,
            batch_size=config.batch_size,
            seed=seed,
            start_indices=start_indices,
            model_n_jobs=model_n_jobs,
        )
        df_round["round_id"] = round_id
        df_round["seed"] = seed
        round_export = make_round_export(df_round, df_exp, index_column)
        round_export.to_csv(round_dir / f"round_{round_id - 1}.csv", index=False)

        final = df_round.iloc[-1]
        best_summary = ", ".join(f"{obj}_best={final[f'{obj}_best']:.2f}" for obj in config.objectives)
        print(f"  Final: {best_summary}")
        return df_round

    round_ids = list(range(1, num_seeds + 1))
    if parallel_rounds > 1:
        with ThreadPoolExecutor(max_workers=parallel_rounds) as executor:
            all_results = list(executor.map(run_one_round, round_ids))
    else:
        all_results = [run_one_round(round_id) for round_id in round_ids]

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
        f.write("Greedy Benchmark Timing Information\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Dataset: {config.dataset}\n")
        f.write(f"Number of start-point rounds: {num_seeds}\n")
        f.write(f"Budget per round: {config.budget} experiments\n")
        f.write(f"Total experiments: {num_seeds * config.budget}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Objectives: {config.objectives}\n")
        f.write(f"Objective modes: {config.objective_modes}\n")
        f.write("Greedy policy: SynBO GP posterior mean (Matérn-5/2 ARD, pure exploitation)\n")
        f.write(f"Start points loaded from: {start_point_path}\n\n")
        f.write("-" * 80 + "\n")
        f.write("Timing Information:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Start time: {start_datetime}\n")
        f.write(f"End time: {end_datetime}\n")
        f.write(f"Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)\n")
        f.write(f"Average time per round: {total_time / num_seeds:.2f} seconds\n\n")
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
