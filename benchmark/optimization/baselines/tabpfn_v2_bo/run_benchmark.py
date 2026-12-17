"""Run a TabPFN v2 + expected improvement baseline on finite HTE datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from tabpfn import TabPFNRegressor


HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[2] / "datasets"
BATCH_SIZE = 2
N_ESTIMATORS = 8
CHUNK_SIZE = 512
BUDGET = 20


@dataclass(frozen=True)
class DatasetConfig:
    objective: str
    descriptor_factors: tuple[str, ...]
    descriptor_suffix: str
    numeric_factors: tuple[str, ...] = ()


DATASETS = {
    "B-H_HTE": DatasetConfig(
        "yield", ("aryl_halide", "additive", "base", "ligand"), "dft"
    ),
    "CHA_HTE": DatasetConfig(
        "yield", ("base", "ligand", "solvent"), "dft", ("concentration", "temperature")
    ),
    "suzuki_HTE": DatasetConfig(
        "mp_yield", ("solvent", "ligand", "reactant1", "reactant2", "base"), "dft"
    ),
}


def load_features(
    frame: pd.DataFrame, config: DatasetConfig, directory: Path
) -> np.ndarray:
    blocks = []
    for factor in config.descriptor_factors:
        path = directory / "descriptors" / f"{factor}_{config.descriptor_suffix}.csv"
        descriptors = pd.read_csv(path, index_col=0).select_dtypes(include="number")
        if not descriptors.index.is_unique or not frame[factor].isin(descriptors.index).all():
            raise ValueError(f"Invalid descriptor lookup for {factor} in {path}")
        blocks.append(descriptors.loc[frame[factor]].to_numpy(dtype=np.float64))
    if config.numeric_factors:
        blocks.append(frame[list(config.numeric_factors)].to_numpy(dtype=np.float64))
    features = np.column_stack(blocks)
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite input features in {directory.name}")
    return features[:, np.ptp(features, axis=0) > 0]


def expected_improvement(
    model: TabPFNRegressor,
    train_x: np.ndarray,
    train_y: np.ndarray,
    candidates: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    model.fit(train_x, train_y)
    best = float(train_y.max())
    scores = []
    for offset in range(0, len(candidates), chunk_size):
        prediction = model.predict(
            candidates[offset : offset + chunk_size], output_type="full", quantiles=[]
        )
        logits = prediction["logits"]
        criterion = prediction["criterion"].to(logits.device)
        scores.append(criterion.ei(logits, best).clamp_min(0).detach().cpu().numpy())
    acquisition = np.concatenate(scores)
    if not np.isfinite(acquisition).all():
        raise RuntimeError("TabPFN returned non-finite expected improvement scores")
    return acquisition


def run_round(
    model: TabPFNRegressor,
    frame: pd.DataFrame,
    features: np.ndarray,
    config: DatasetConfig,
    start: list[int],
    round_id: int,
    budget: int,
    chunk_size: int,
    *,
    batch_size: int = BATCH_SIZE,
    stop_threshold: float | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(round_id)
    columns = [*config.descriptor_factors, *config.numeric_factors, config.objective]
    yields = frame[config.objective].to_numpy(dtype=float)
    positions = np.asarray(start, dtype=int)
    acquisition = "initial"
    scores = np.full(len(positions), np.nan)
    seen = np.zeros(len(frame), dtype=bool)
    history = positions.copy()
    batches = []

    while True:
        seen[positions] = True
        observed = yields[history]
        batch = frame.iloc[positions][columns].copy()
        batch.insert(0, "sample_index", frame["index"].to_numpy()[positions])
        batch.insert(0, "batch", len(batches))
        batch["batch_size"] = len(positions)
        batch["n_experiments"] = len(history)
        batch["round_id"] = round_id
        batch["seed"] = round_id
        batch["acquisition"] = acquisition
        batch["acquisition_score"] = scores
        best = observed.max()
        batch[f"{config.objective}_best"] = best
        batches.append(batch)
        if len(history) == budget or (stop_threshold is not None and best >= stop_threshold):
            return pd.concat(batches, ignore_index=True)

        # Randomize ties reproducibly, including when all observed yields are equal.
        pool = rng.permutation(np.flatnonzero(~seen))
        if np.ptp(observed) == 0:
            acquisition = "constant_target_random"
            candidate_scores = np.zeros(len(pool))
        else:
            acquisition = "EI"
            candidate_scores = expected_improvement(
                model, features[history], observed, features[pool], chunk_size
            )
        count = min(batch_size, budget - len(history))
        ranking = np.argsort(-candidate_scores, kind="stable")[:count]
        positions = pool[ranking]
        scores = candidate_scores[ranking]
        history = np.concatenate((history, positions))


def load_start_points(directory: Path) -> dict[str, list[int]]:
    starts = json.loads((directory / "start_point.json").read_text(encoding="utf-8"))
    if directory.name == "B-H_HTE":
        extra = json.loads(
            (directory / "start_point-seed-199.json").read_text(encoding="utf-8")
        )
        offset = len(starts)
        for round_id in range(1, len(extra) + 1):
            starts[f"round{offset + round_id}"] = extra[f"round{round_id}"]
    return starts


def write_round(output: Path, round_id: int, result: pd.DataFrame) -> Path:
    destination = output / f"round_{round_id - 1}.csv"
    with TemporaryDirectory(dir=output) as tmp_dir:
        tmp = Path(tmp_dir) / destination.name
        result.to_csv(tmp, index=False)
        tmp.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--estimators", type=int, default=N_ESTIMATORS)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()

    config = DATASETS[args.dataset]
    directory = DATA_ROOT / args.dataset
    frame = pd.read_csv(directory / f"{args.dataset}.csv")
    starts = load_start_points(directory)
    if not 0 < args.rounds <= len(starts):
        parser.error(f"--rounds must be between 1 and {len(starts)}")
    if not BATCH_SIZE <= args.budget <= len(frame):
        parser.error(f"--budget must be between {BATCH_SIZE} and {len(frame)}")
    if args.estimators < 1 or args.chunk_size < 1:
        parser.error("--estimators and --chunk-size must both be positive")
    for round_id in range(1, args.rounds + 1):
        start = starts.get(f"round{round_id}")
        if (
            not isinstance(start, list)
            or len(start) != BATCH_SIZE
            or any(type(pos) is not int or not 0 <= pos < len(frame) for pos in start)
            or len(set(start)) != BATCH_SIZE
        ):
            raise ValueError(f"Invalid row positions in start_point.json for round{round_id}")
    if frame["index"].isna().any() or not frame["index"].is_unique:
        raise ValueError("Candidate IDs in the index column must be unique and non-null")
    if not np.isfinite(frame[config.objective].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite objective values in {args.dataset}")
    features = load_features(frame, config, directory)

    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    output = args.output_dir / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    for round_id in range(1, args.rounds + 1):
        model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2,
            device=args.device,
            n_estimators=args.estimators,
            random_state=round_id,
        )
        result = run_round(
            model,
            frame,
            features,
            config,
            starts[f"round{round_id}"],
            round_id,
            args.budget,
            args.chunk_size,
        )
        destination = write_round(output, round_id, result)
        print(f"Round {round_id}/{args.rounds}: {destination}", flush=True)


if __name__ == "__main__":
    main()
