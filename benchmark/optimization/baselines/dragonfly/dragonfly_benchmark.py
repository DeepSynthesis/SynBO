"""Dragonfly benchmark helpers for HTE datasets.

The scripts in this directory mirror the EDBO+ benchmark layout while using
Dragonfly's GP bandit with acquisition maximisation over actual untested
HTE candidates. Only selected candidates' oracle values are passed back to
the optimiser; the finite adapter maintains model and batch state.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import copy
import json
from pathlib import Path
import random
import time
from typing import Iterable

import numpy as np
import pandas as pd
import pareto
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from pymoo.mcdm.high_tradeoff import HighTradeoffPoints
from scipy.spatial.distance import cdist, euclidean
from sklearn.preprocessing import MinMaxScaler

from dragonfly_finite import FiniteCandidateGPBandit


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
    exclude_feature_columns: tuple[str, ...] = ()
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


def is_pareto(objectives: np.ndarray) -> np.ndarray:
    is_efficient = np.ones(objectives.shape[0], dtype=bool)
    for i, c in enumerate(objectives):
        is_efficient[i] = np.all(np.any(objectives[:i] > c, axis=1)) and np.all(np.any(objectives[i + 1 :] > c, axis=1))
    return is_efficient


class BenchmarkMetrics:
    def __init__(
        self,
        df_ground: pd.DataFrame,
        index_column: str,
        objective_names: list[str],
        objective_modes: list[str],
        objective_thresholds: list[float | None] | None = None,
    ):
        self.df_ground = df_ground
        self.index_column = index_column
        self.objective_names = objective_names
        self.objective_modes = objective_modes
        self.objective_thresholds = objective_thresholds

        self.objective_values_ground = self.get_objective_values(df_ground)
        self.pareto_ground, _ = self.get_pareto_points(self.objective_values_ground)
        self.tradeoff_ground = self.get_high_tradeoff_points(self.pareto_ground)

        self.scaler_ground = MinMaxScaler()
        self.scaler_ground.fit(self.objective_values_ground)
        self.hypervolume_ground = self.get_hypervolume(
            self.pareto_ground,
            self.objective_thresholds,
        )

    def get_objective_values(self, df: pd.DataFrame) -> np.ndarray:
        predata = []
        for obj, mode in zip(self.objective_names, self.objective_modes):
            values = df[obj].astype(float).to_numpy()
            predata.append(-values if mode == "min" else values)
        return np.array(predata).T

    def get_pareto_points(self, objective_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if objective_values.shape[1] == 1:
            best = float(np.max(objective_values[:, 0]))
            is_best = np.isclose(objective_values[:, 0], best)
            return np.array([[best]], dtype=float), is_best
        pareto_ground = pareto.eps_sort(
            tables=objective_values,
            objectives=np.arange(len(self.objective_names)),
            maximize_all=True,
        )
        idx_pareto = is_pareto(objectives=-objective_values)
        return np.array(pareto_ground), idx_pareto

    def get_high_tradeoff_points(self, pareto_points: np.ndarray) -> np.ndarray | list:
        if len(pareto_points) == 0:
            return []
        scaler_pareto = MinMaxScaler()
        pareto_scaled = scaler_pareto.fit_transform(pareto_points)
        try:
            tradeoff = HighTradeoffPoints()
            tradeoff_args = tradeoff.do(-pareto_scaled)
            return pareto_points[tradeoff_args]
        except Exception:
            return []

    def get_hypervolume(
        self,
        pareto_points: np.ndarray,
        thresholds: list[float | None] | None,
    ) -> float:
        if len(pareto_points) == 0:
            return 0.0

        references = copy.deepcopy(thresholds)
        if references is None:
            references = [None] * len(self.objective_names)

        for i, value in enumerate(references):
            if value is None:
                references[i] = float(np.min(self.objective_values_ground, axis=0)[i])
            elif self.objective_modes[i] == "min":
                references[i] = -float(value)

        references_scaled = self.scaler_ground.transform(np.array([references]))[0]
        pareto_points_scaled = self.scaler_ground.transform(pareto_points)

        if pareto_points_scaled.shape[1] == 1:
            return float(max(0.0, np.max(pareto_points_scaled[:, 0]) - references_scaled[0]))

        hv = Hypervolume(ref_point=torch.tensor(references_scaled, dtype=torch.float32))
        return float(hv.compute(pareto_Y=torch.tensor(pareto_points_scaled, dtype=torch.float32)))

    def get_distance_tradeoff_to_ground(self, set_of_points: np.ndarray) -> float | str:
        if len(self.tradeoff_ground) == 0:
            return "NA"
        d_ij = []
        for tradeoff_point_ground in np.atleast_2d(self.tradeoff_ground):
            d_i = [euclidean(point, tradeoff_point_ground) for point in set_of_points]
            d_ij.append(np.min(d_i))
        return float(np.max(d_ij))

    def get_maximin_distance_pareto_to_ground(self, pareto_set: np.ndarray) -> float:
        d_ij = []
        for pareto_point_ground in self.pareto_ground:
            d_i = [euclidean(point, pareto_point_ground) for point in pareto_set]
            d_ij.append(np.min(d_i))
        return float(np.max(d_ij))

    def evaluate_step(
        self,
        batch: int,
        seed: int,
        batch_size: int,
        selected_indices: list[int],
        batch_indices: list[int],
        acquisition: str,
    ) -> list[dict]:
        selected_df = self.df_ground[self.df_ground[self.index_column].isin(selected_indices)]
        cumulative_y = self.get_objective_values(selected_df)
        pareto_train, _ = self.get_pareto_points(cumulative_y)
        hypervolume_train = self.get_hypervolume(pareto_train, self.objective_thresholds)
        hv_completed = (hypervolume_train / self.hypervolume_ground) * 100 if self.hypervolume_ground > 0 else 0.0

        best_values = {}
        for obj, mode in zip(self.objective_names, self.objective_modes):
            values = pd.to_numeric(selected_df[obj], errors="coerce")
            best_values[f"{obj}_best"] = float(values.min() if mode == "min" else values.max())

        errors = {}
        for obj in self.objective_names:
            errors[f"MAE_{obj}"] = "NaN"
            errors[f"RMSE_{obj}"] = "NaN"
            errors[f"R2_{obj}"] = "NaN"

        rows = []
        for sample_index in batch_indices:
            row = self.df_ground.loc[self.df_ground[self.index_column] == sample_index].iloc[0]
            result = {
                "batch": batch,
                "init_method": "dragonfly_with_start_points",
                "init_sample": seed,
                "batch_size": batch_size,
                "n_experiments": len(selected_indices),
                "thresholds": self.objective_thresholds,
                "dmaximin_pareto": self.get_maximin_distance_pareto_to_ground(pareto_train),
                "acquisition": acquisition,
                "dmaximin_tradeoff": self.get_distance_tradeoff_to_ground(cumulative_y),
                "hypervolume_ground": self.hypervolume_ground,
                "hypervolume_sampled": hypervolume_train,
                "hypervolume completed (%)": hv_completed,
                "sample_index": int(sample_index),
            }
            result.update(errors)
            for obj in self.objective_names:
                result[f"{obj}"] = float(row[obj])
            result.update(best_values)
            rows.append(result)
        return rows


def generate_desc_file(
    df_ground: pd.DataFrame,
    desc_dfs: dict[str, pd.DataFrame],
    desc_columns: Iterable[str],
    include: tuple[str, ...] = ("number",),
) -> pd.DataFrame:
    res_df = df_ground.copy()
    for col in [c for c in desc_columns if c in res_df.columns]:
        desc_table = desc_dfs[col].select_dtypes(include=list(include)).copy()
        desc_table = desc_table.loc[:, desc_table.nunique(dropna=False) > 1]
        desc_table.columns = [f"{col}_{name}_{i + 1}" for i, name in enumerate(desc_table.columns)]
        res_df = res_df.merge(desc_table, left_on=col, right_index=True, how="left")
        res_df.drop([col], axis=1, inplace=True)
    return res_df


def make_feature_matrix(df_ground: pd.DataFrame, feature_columns: list[str]) -> tuple[np.ndarray, MinMaxScaler]:
    features = df_ground[feature_columns].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True)).fillna(0.0)
    keep_columns = features.columns[features.nunique(dropna=False) > 1].tolist()
    if not keep_columns:
        raise ValueError("No varying numeric feature columns are available for Dragonfly.")

    scaler = MinMaxScaler()
    feature_matrix = scaler.fit_transform(features[keep_columns].to_numpy(dtype=float))
    return np.clip(feature_matrix, 0.0, 1.0), scaler


def build_scalar_scores(
    df_ground: pd.DataFrame,
    objectives: list[str],
    objective_modes: list[str],
) -> np.ndarray:
    # Single-objective BO needs no oracle-wide outcome normalisation.
    if len(objectives) == 1:
        values = df_ground[objectives[0]].astype(float).to_numpy()
        return -values if objective_modes[0] == "min" else values
    transformed = []
    for obj, mode in zip(objectives, objective_modes):
        values = df_ground[obj].astype(float).to_numpy()
        values = -values if mode == "min" else values
        span = values.max() - values.min()
        if span == 0:
            transformed.append(np.ones_like(values))
        else:
            transformed.append((values - values.min()) / span)
    return np.mean(np.vstack(transformed), axis=0)


def closest_unused_index(
    point: np.ndarray,
    feature_matrix: np.ndarray,
    index_values: np.ndarray,
    selected: set[int],
) -> int:
    available_mask = np.array([idx not in selected for idx in index_values])
    if not available_mask.any():
        raise RuntimeError("No untested candidates remain.")

    available_features = feature_matrix[available_mask]
    available_indices = index_values[available_mask]
    distances = cdist(np.asarray(point, dtype=float).reshape(1, -1), available_features)[0]
    return int(available_indices[int(np.argmin(distances))])


class FiniteCandidateMapper:
    """Map continuous proposals to the nearest untested finite candidate.

    Descriptor features naturally occur in reagent/site blocks. Computing the
    distance to each unique block value and gathering those costs for every
    candidate is equivalent to a full Euclidean nearest-neighbour search, but
    avoids materialising an ``n_candidates x n_features`` difference array for
    every Dragonfly proposal. This is especially important for GB1's 160,000
    one-hot combinations.
    """

    def __init__(
        self,
        feature_matrix: np.ndarray,
        index_values: np.ndarray,
        feature_groups: list[list[int]],
    ) -> None:
        self.feature_matrix = feature_matrix
        self.index_values = np.asarray(index_values, dtype=int)
        self.position_by_index = {int(index): position for position, index in enumerate(self.index_values)}
        self.blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        covered: set[int] = set()
        for group in feature_groups:
            positions = np.asarray(sorted(set(group)), dtype=int)
            if positions.size == 0:
                continue
            covered.update(int(position) for position in positions)
            options, inverse = np.unique(feature_matrix[:, positions], axis=0, return_inverse=True)
            self.blocks.append((positions, options, inverse))

        remaining = sorted(set(range(feature_matrix.shape[1])) - covered)
        if remaining:
            positions = np.asarray(remaining, dtype=int)
            options, inverse = np.unique(feature_matrix[:, positions], axis=0, return_inverse=True)
            self.blocks.append((positions, options, inverse))
        if not self.blocks:
            raise ValueError("At least one feature block is required for candidate mapping")

    def closest_unused(self, point: np.ndarray, unavailable: set[int]) -> int:
        point = np.asarray(point, dtype=float)
        costs = np.zeros(len(self.index_values), dtype=float)
        for positions, options, inverse in self.blocks:
            block_costs = np.sum((options - point[positions]) ** 2, axis=1)
            costs += block_costs[inverse]
        for index in unavailable:
            position = self.position_by_index.get(int(index))
            if position is not None:
                costs[position] = np.inf
        best_position = int(np.argmin(costs))
        if not np.isfinite(costs[best_position]):
            raise RuntimeError("No untested candidates remain.")
        return int(self.index_values[best_position])


def resolve_start_indices(
    start_positions: list[int] | None,
    index_values: np.ndarray,
    batch_size: int,
) -> list[int]:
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


def ensure_index_column(df_exp: pd.DataFrame, index_column: str = "index") -> pd.DataFrame:
    """Return a frame with a unique integer candidate index."""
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


def make_round_export(df_round: pd.DataFrame, df_exp: pd.DataFrame, index_column: str) -> pd.DataFrame:
    """Attach original candidate columns to Dragonfly's per-round trace."""
    metadata_columns = [
        column
        for column in df_round.columns
        if column not in set(df_exp.columns) - {index_column}
    ]
    result = df_round[metadata_columns].copy()
    lookup = df_exp.drop_duplicates(index_column).set_index(index_column)
    for column in df_exp.columns:
        if column == index_column:
            continue
        result[column] = result["sample_index"].map(lookup[column])
    return result


def run_dragonfly_round(
    df_ground: pd.DataFrame,
    index_column: str,
    objectives: list[str],
    objective_modes: list[str],
    feature_columns: list[str],
    budget: int,
    batch_size: int,
    seed: int,
    start_indices: list[int] | None,
    feature_matrix: np.ndarray | None = None,
    candidate_mapper: FiniteCandidateMapper | None = None,
    scalar_scores: np.ndarray | None = None,
    metrics: BenchmarkMetrics | None = None,
) -> pd.DataFrame:

    np.random.seed(seed)
    random.seed(seed)

    if feature_matrix is None:
        feature_matrix, _ = make_feature_matrix(df_ground, feature_columns)
    index_values = df_ground[index_column].astype(int).to_numpy()
    # candidate_mapper remains accepted for existing callers; acquisition search
    # now evaluates the finite feature matrix directly, without projection.
    if budget <= 0 or batch_size <= 0 or budget > len(index_values):
        raise ValueError("Budget and batch size must be positive; budget cannot exceed candidates")
    if scalar_scores is None:
        scalar_scores = build_scalar_scores(df_ground, objectives, objective_modes)
    opt = FiniteCandidateGPBandit(feature_matrix, index_values)

    if metrics is None:
        metrics = BenchmarkMetrics(
            df_ground=df_ground,
            index_column=index_column,
            objective_names=objectives,
            objective_modes=objective_modes,
            objective_thresholds=[None] * len(objectives),
        )

    selected_order: list[int] = []
    result_rows: list[dict] = []
    steps = (budget + batch_size - 1) // batch_size

    # start_point.json stores zero-based row positions, matching the main benchmark runner.
    valid_start_indices = resolve_start_indices(start_indices, index_values, batch_size)

    for step in range(steps):
        current_batch_size = min(batch_size, budget - len(selected_order))
        if step == 0:
            batch_indices = valid_start_indices[:current_batch_size]
            remaining = np.array([idx for idx in index_values if idx not in batch_indices])
            missing = current_batch_size - len(batch_indices)
            if missing:
                batch_indices.extend(np.random.choice(remaining, missing, replace=False).tolist())
        else:
            batch_indices = []
            for _ in range(current_batch_size):
                try:
                    batch_indices.append(opt.ask_index())
                except Exception as exc:
                    raise RuntimeError(
                        f"Dragonfly acquisition failed for seed {seed}, step {step + 1}"
                    ) from exc

        selected_order.extend(batch_indices)
        # Reveal this batch's outcomes only after every recommendation is fixed.
        opt.tell_indices([(idx, float(scalar_scores[opt.position_by_index[idx]]))
                          for idx in batch_indices])

        batch_rows = metrics.evaluate_step(
            batch=step,
            seed=seed,
            batch_size=current_batch_size,
            selected_indices=selected_order,
            batch_indices=batch_indices,
            acquisition="DragonflyFiniteGPBanditScalarizedMean",
        )
        for row, qinfo in zip(batch_rows, opt.history.query_qinfos[-current_batch_size:]):
            row["dragonfly_acq"] = getattr(qinfo, "curr_acq", "initial")
            row["dragonfly_step"] = qinfo.step_idx
            row["dragonfly_gp_observations"] = getattr(qinfo, "gp_observations", 0)
            row["dragonfly_model_builds"] = getattr(qinfo, "model_builds", 0)
        result_rows.extend(batch_rows)

        final_row = result_rows[-1]
        print(f"  Step {step + 1}/{steps}: n={final_row['n_experiments']}, " f"HV={final_row['hypervolume completed (%)']:.2f}%")

    return pd.DataFrame(result_rows)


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
    feature_columns = [col for col in df_ground.columns if col not in {index_column, *config.objectives, *config.exclude_feature_columns}]
    feature_matrix, _ = make_feature_matrix(df_ground, feature_columns)
    scalar_scores = build_scalar_scores(df_ground, config.objectives, config.objective_modes)
    metrics = BenchmarkMetrics(
        df_ground=df_ground,
        index_column=index_column,
        objective_names=config.objectives,
        objective_modes=config.objective_modes,
        objective_thresholds=[None] * len(config.objectives),
    )

    start_point_path = dataset_path.parent / "start_point.json"
    with open(start_point_path, "r") as f:
        start_points = json.load(f)

    steps = (config.budget + config.batch_size - 1) // config.batch_size
    label_benchmark = f"Dragonfly_for_{dataset_path.name}"
    print(f"Dragonfly Benchmark with {num_seeds} Random Seeds")
    print(f"Dataset: {config.dataset}")
    print(f"Budget: {config.budget} experiments ({steps} steps, batch size {config.batch_size})")
    print(f"Objectives: {config.objectives}")
    print(f"Feature columns: {feature_matrix.shape[1]}")

    all_results = []
    results_dir = base_dir / "results"
    batch_dir = results_dir / dataset_path.stem
    results_dir.mkdir(exist_ok=True)
    batch_dir.mkdir(exist_ok=True)

    for round_id in range(1, num_seeds + 1):
        seed = round_id
        start_key = f"round{round_id}"
        start_indices = start_points.get(start_key)

        print(f"\n[Round {round_id}/{num_seeds}] Seed = {seed}")
        if start_indices is not None:
            print(f"Using start indices from {start_key}: {start_indices}")
        else:
            print(f"Warning: No start indices found for {start_key}, using random initialization")

        df_round = run_dragonfly_round(
            df_ground=df_ground,
            index_column=index_column,
            objectives=config.objectives,
            objective_modes=config.objective_modes,
            feature_columns=feature_columns,
            budget=config.budget,
            batch_size=config.batch_size,
            seed=seed,
            start_indices=start_indices,
            feature_matrix=feature_matrix,
            scalar_scores=scalar_scores,
            metrics=metrics,
        )
        df_round["round_id"] = round_id
        df_round["seed"] = seed
        round_export = make_round_export(df_round, df_exp, index_column)
        round_export.to_csv(batch_dir / f"round_{round_id - 1}.csv", index=False)
        all_results.append(df_round)

    end_time = time.time()
    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_time = end_time - start_time

    if all_results:
        df_merged = pd.concat(all_results, ignore_index=True)
        merged_filename = results_dir / f"merged_{label_benchmark}"
        df_merged.to_csv(merged_filename, index=False)
        final_hvs = df_merged.groupby("round_id")["hypervolume completed (%)"].last()

        agg = {"hypervolume completed (%)": ["mean", "std"], "n_experiments": "mean"}
        for obj in config.objectives:
            agg[f"{obj}_best"] = "mean"
        df_mean = df_merged.groupby("batch").agg(agg).reset_index()
        mean_columns = ["batch", "hv_mean", "hv_std", "n_experiments_mean"]
        mean_columns.extend([f"{obj}_best_mean" for obj in config.objectives])
        df_mean.columns = mean_columns
        mean_filename = results_dir / f"mean_{label_benchmark}"
        df_mean.to_csv(mean_filename, index=False)
    else:
        merged_filename = None
        mean_filename = None
        final_hvs = pd.Series(dtype=float)

    timing_filename = results_dir / f"timing_{dataset_path.name.replace('.csv', '')}.txt"
    with open(timing_filename, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Dragonfly Benchmark Timing Information\n")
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
        if not final_hvs.empty:
            f.write("-" * 80 + "\n")
            f.write("Performance Summary:\n")
            f.write("-" * 80 + "\n")
            f.write(f"Final Hypervolume (%):\n")
            f.write(f"  Mean: {final_hvs.mean():.2f}%\n")
            f.write(f"  Std:  {final_hvs.std():.2f}%\n")
            f.write(f"  Min:  {final_hvs.min():.2f}%\n")
            f.write(f"  Max:  {final_hvs.max():.2f}%\n")
        f.write("\n" + "=" * 80 + "\n")

    print("\nBenchmark completed successfully!")
    print(f"  Merged results: {merged_filename}")
    print(f"  Mean results: {mean_filename}")
    print(f"  Batch results: {batch_dir}")
    print(f"  Timing info: {timing_filename}")
    print(f"  Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
