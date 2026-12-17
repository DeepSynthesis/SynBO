"""Shared Gryffin benchmark helpers for HTE datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
import warnings

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
from gryffin import Gryffin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


@dataclass(frozen=True)
class DatasetConfig:
    dataset: str
    desc_columns: list[str]
    desc_suffix: str | list[str]
    objectives: list[str]
    objective_modes: list[str]
    budget: int
    batch_size: int
    objective_tolerances: tuple[float, ...] | None = None
    index_column: str = "index"
    drop_columns: tuple[str, ...] = ()
    n_components: int | None = 50
    variance_threshold: float = 0.95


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


def build_category_descriptors(
    desc_dfs: dict[str, pd.DataFrame],
    desc_columns: list[str],
    n_components: int | None = None,
    variance_threshold: float = 0.95,
) -> dict[str, dict[str, list[float]]]:
    category_descriptors = {}
    for col in desc_columns:
        desc_table = desc_dfs[col].select_dtypes(include=["number"]).copy()
        desc_table = desc_table.loc[:, desc_table.std() > 0]
        n_cats = len(desc_table)
        n_desc = desc_table.shape[1]
        if n_cats < 2 or n_desc == 0:
            raise ValueError(f"{col} descriptors do not contain enough varying numeric values.")

        desc_scaled = StandardScaler().fit_transform(desc_table.values)
        max_components = min(n_cats - 1, n_desc)
        if n_components is not None:
            n_comp = min(n_components, max_components)
        else:
            pca_full = PCA(n_components=max_components)
            pca_full.fit(desc_scaled)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            n_comp = min(int(np.searchsorted(cumvar, variance_threshold) + 1), max_components)

        pca = PCA(n_components=n_comp)
        desc_reduced = pca.fit_transform(desc_scaled)
        explained = pca.explained_variance_ratio_.sum()
        print(f"  [{col}] {n_cats} categories: {n_desc} descriptors -> {n_comp} PCA components (explained variance: {explained:.3f})")
        category_descriptors[col] = {str(cat_name): desc_reduced[i].tolist() for i, cat_name in enumerate(desc_table.index)}
    return category_descriptors


def create_gryffin_config(
    df_ground: pd.DataFrame,
    category_descriptors: dict[str, dict[str, list[float]]],
    config: DatasetConfig,
    random_seed: int,
) -> dict:
    gryffin_config = {
        "general": {
            "num_cpus": 24,
            "auto_desc_gen": False,
            "batches": 1,
            "sampling_strategies": config.batch_size,
            "boosted": False,
            "caching": False,
            "random_seed": random_seed,
            "acquisition_optimizer": "genetic",
            "dist_param": 0.2,
            "verbosity": 0,
        },
        "parameters": [],
        "objectives": [],
    }
    tolerances = config.objective_tolerances or tuple([1.0] * len(config.objectives))
    for obj, mode, tolerance in zip(config.objectives, config.objective_modes, tolerances):
        gryffin_config["objectives"].append({"name": obj, "goal": mode, "tolerance": tolerance, "absolute": False})

    excluded_columns = {config.index_column, *config.objectives, *config.drop_columns}
    param_columns = [col for col in df_ground.columns if col not in excluded_columns]
    for col in param_columns:
        if col in config.desc_columns:
            category_details = category_descriptors[col]
            desc_matrix = np.array(list(category_details.values()))
            if desc_matrix.std() == 0:
                print(f"Notice: {col} descriptors have no variation, skipping.")
                continue
            gryffin_config["parameters"].append(
                {
                    "name": col,
                    "type": "categorical",
                    "category_details": category_details,
                }
            )
        else:
            values = pd.to_numeric(df_ground[col], errors="coerce")
            min_val = values.min()
            max_val = values.max()
            if pd.isna(min_val) or pd.isna(max_val) or min_val == max_val:
                print(f"Notice: {col} has no usable variation, skipping.")
                continue
            gryffin_config["parameters"].append(
                {
                    "name": col,
                    "type": "continuous",
                    "low": float(min_val),
                    "high": float(max_val),
                }
            )
            print(f"  [{col}] -> continuous [{min_val}, {max_val}]")
    return gryffin_config


def evaluate_experiment(
    df_origin: pd.DataFrame,
    df_ground: pd.DataFrame,
    params_dict: dict,
    desc_columns: list[str],
    objectives: list[str],
) -> tuple[pd.Series, pd.Series]:
    cat_cols = [col for col in params_dict if col in desc_columns]
    cont_cols = [col for col in params_dict if col not in desc_columns]

    mask = pd.Series([True] * len(df_origin), index=df_origin.index)
    for col in cat_cols:
        mask &= df_origin[col].astype(str) == str(params_dict[col])

    df_filtered_origin = df_origin[mask]
    df_filtered_ground = df_ground[mask]
    if len(df_filtered_origin) == 0:
        print("  Notice: No exact match found, falling back to nearest neighbor.")
        df_filtered_origin = df_origin
        df_filtered_ground = df_ground

    if cont_cols:
        cont_vals = np.array([params_dict[col] for col in cont_cols], dtype=float)
        cont_ground = df_filtered_ground[cont_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
        distances = np.sqrt(((cont_ground - cont_vals) ** 2).sum(axis=1))
        closest_idx = int(distances.argmin())
    else:
        closest_idx = 0

    return df_filtered_origin.iloc[closest_idx], df_filtered_ground.iloc[closest_idx][objectives]


def get_starting_point_params(df_origin: pd.DataFrame, start_indices: list[int], config: DatasetConfig) -> list[dict]:
    excluded_columns = {config.index_column, *config.objectives, *config.drop_columns}
    param_columns = [col for col in df_origin.columns if col not in excluded_columns]
    index_values = df_origin[config.index_column].to_numpy()
    starting_params = []
    for position in start_indices:
        position = int(position)
        if position < 0 or position >= len(index_values):
            raise ValueError(f"Start position is outside the dataset: {position}")

        sample_index = index_values[position]
        row = df_origin.loc[df_origin[config.index_column] == sample_index]
        row = row.iloc[0]
        params = {}
        for col in param_columns:
            params[col] = str(row[col]) if col in config.desc_columns else float(row[col])
        starting_params.append(params)
    return starting_params


def make_random_params(gryffin_config: dict) -> dict:
    params = {}
    for single_p in gryffin_config["parameters"]:
        if single_p["type"] == "categorical":
            params[single_p["name"]] = np.random.choice(list(single_p["category_details"].keys()))
        else:
            params[single_p["name"]] = np.random.uniform(single_p["low"], single_p["high"])
    return params


def run_gryffin_benchmark(
    df_origin: pd.DataFrame,
    df_ground: pd.DataFrame,
    gryffin_config: dict,
    config: DatasetConfig,
    start_indices: list[int] | None,
) -> pd.DataFrame:
    gryffin = Gryffin(config_dict=gryffin_config)
    observations = []
    results = []
    num_iterations = int(config.budget / config.batch_size)
    print(f"  Total iterations: {num_iterations} (budget={config.budget}, batch_size={config.batch_size})")

    for iteration in tqdm(range(num_iterations), desc="Gryffin iterations", unit="iter", leave=False):
        if len(observations) == 0:
            if start_indices:
                tqdm.write("  [Starting from provided indices]")
                params = get_starting_point_params(df_origin, start_indices, config)[: config.batch_size]
                while len(params) < config.batch_size:
                    params.append(make_random_params(gryffin_config))
            else:
                params = [make_random_params(gryffin_config) for _ in range(config.batch_size)]
        else:
            params = gryffin.recommend(observations=observations)

        for proposed in params:
            result, obs = evaluate_experiment(
                df_origin=df_origin,
                df_ground=df_ground,
                params_dict=proposed,
                desc_columns=config.desc_columns,
                objectives=config.objectives,
            )
            obs_dict = dict(proposed)
            for obj in config.objectives:
                obs_dict[obj] = float(obs[obj])
            observations.append(obs_dict)
            results.append(result)
    return pd.DataFrame(results)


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

    print("\nBuilding category descriptors (with PCA)...")
    category_descriptors = build_category_descriptors(
        desc_dfs=desc_dfs,
        desc_columns=config.desc_columns,
        n_components=config.n_components,
        variance_threshold=config.variance_threshold,
    )

    start_point_path = dataset_path.parent / "start_point.json"
    try:
        with open(start_point_path, "r", encoding="utf-8") as f:
            start_points = json.load(f)
        print(f"\nLoaded start points from: {start_point_path}")
    except FileNotFoundError:
        print(f"\nNotice: {start_point_path} not found, will use random initialization")
        start_points = {}

    label_benchmark = f"Gryffin_for_{dataset_path.name}"
    all_results = []
    print(f"\nGryffin Benchmark with {num_seeds} Random Seeds")
    print(f"Dataset: {config.dataset}")
    print(f"Budget: {config.budget} experiments ({int(config.budget / config.batch_size)} steps x {config.batch_size} batch size)")
    print(f"Objectives: {config.objectives}")
    print(f"Desc columns: {config.desc_columns}")

    for round_id in tqdm(range(1, num_seeds + 1), desc="Gryffin rounds", unit="round"):
        seed = round_id
        np.random.seed(seed)
        start_key = f"round{round_id}"
        start_indices = start_points.get(start_key)
        tqdm.write(f"[Round {round_id}/{num_seeds}] Seed = {seed}")
        if start_indices is not None:
            tqdm.write(f"Using start indices from {start_key}: {start_indices}")
        else:
            tqdm.write(f"Notice: No start indices found for {start_key}, using random initialization")

        tqdm.write("Creating Gryffin configuration...")
        gryffin_config = create_gryffin_config(df_exp, category_descriptors, config, random_seed=seed)
        df_round = run_gryffin_benchmark(
            df_origin=df_exp,
            df_ground=df_exp,
            gryffin_config=gryffin_config,
            config=config,
            start_indices=start_indices,
        )
        df_round["round_id"] = round_id
        df_round["seed"] = seed
        all_results.append(df_round)

    end_time = time.time()
    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_time = end_time - start_time

    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)
    merged_filename = None
    if all_results:
        df_merged = pd.concat(all_results, ignore_index=True)
        merged_filename = results_dir / f"merged_{label_benchmark}"
        df_merged.to_csv(merged_filename, index=False)
        print(f"\nMerged results saved to: {merged_filename}")

    timing_filename = results_dir / f"timing_{dataset_path.name.replace('.csv', '')}.txt"
    with open(timing_filename, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("Gryffin Benchmark Timing Information\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Dataset: {config.dataset}\n")
        f.write(f"Number of seeds: {num_seeds}\n")
        f.write(f"Budget per seed: {config.budget} experiments\n")
        f.write(f"Total experiments: {num_seeds * config.budget}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Objectives: {config.objectives}\n")
        f.write(f"Objective modes: {config.objective_modes}\n")
        f.write(f"Desc columns: {config.desc_columns}\n\n")
        f.write("-" * 80 + "\n")
        f.write("Timing Information:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Start time: {start_datetime}\n")
        f.write(f"End time: {end_datetime}\n")
        f.write(f"Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)\n")
        f.write(f"Average time per seed: {total_time / num_seeds:.2f} seconds\n")

    print("\nBenchmark completed successfully!")
    print(f"  Merged results: {merged_filename}")
    print(f"  Timing info: {timing_filename}")
    print(f"  Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
