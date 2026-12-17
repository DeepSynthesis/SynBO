"""Run TabPFN v2-BO on the archived Top 0.5% A/B benchmark design."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
import pandas as pd

from run_benchmark import (
    CHUNK_SIZE, DATA_ROOT, DATASETS, N_ESTIMATORS, DatasetConfig, load_features, run_round,
)


METHOD = "TabPFN v2-BO"
SLUG = "tabpfn_v2_bo"
V2_FEATURE_LIMIT = 500


def load_design(reference):
    design = json.loads((reference / "config.json").read_text())
    if (
        design["target_quantile"] != 0.995
        or design["budget"] != 100
        or design["seeds"] != list(range(1, 101))
        or {key: (p["initial"], p["batch"]) for key, p in design["protocols"].items()}
        != {"A": (2, 2), "B": (5, 5)}
    ):
        raise ValueError(f"Unexpected reference design in {reference}")
    aligned = reference / "tabpfn_frozen_features.json"
    if aligned.is_file():
        design["tabpfn_frozen_features"] = json.loads(aligned.read_text())
    return design


def load_task(
    reference, task, spec, frozen=None, *, quantile=0.995,
    initial_sizes=(("A", 2), ("B", 5)), sample_by_choice=False,
):
    archived_input = reference / "inputs" / task
    frame = pd.read_csv(archived_input / "candidates.csv", float_precision="round_trip")
    frame = frame.rename(columns={"candidate_id": "index"})
    objective = frame[spec["target"]].to_numpy(dtype=np.float64)
    if (
        len(frame) != spec["candidates"]
        or not frame["index"].is_unique
        or not np.isfinite(objective).all()
        or float(np.quantile(objective, quantile, method="linear")) != spec["threshold"]
    ):
        raise ValueError(f"Invalid frozen candidate table for {task}")
    positions = {int(candidate): i for i, candidate in enumerate(frame["index"])}
    starts = json.loads((archived_input / "initial_ids.json").read_text())
    for seed, pair in starts.items():
        rng = np.random.default_rng(int(seed))
        if sample_by_choice:
            sample = rng.choice(len(frame), max(size for _, size in initial_sizes), replace=False)
        else:
            sample = rng.permutation(len(frame))
        for protocol, size in initial_sizes:
            if frame.iloc[sample[:size]]["index"].tolist() != pair[protocol]:
                raise ValueError(f"Invalid frozen start for {task}, {protocol}, seed {seed}")
    if frozen is None:
        config = DATASETS[spec["dataset"]]
        features = load_features(frame, config, DATA_ROOT / spec["dataset"])
    else:
        config = DATASETS.get(spec["dataset"])
        if config is None:
            config = DatasetConfig(spec["target"], tuple(spec["factors"]), frozen["descriptor"])
        path = archived_input / "synbo_features.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["sha256"]:
            raise ValueError(f"Unexpected SynBO feature matrix hash for {task}")
        with np.load(path) as arrays:
            features = arrays["x"]
            if arrays["dims"].tolist() != spec["synbo_dims"]:
                raise ValueError(f"Unexpected SynBO descriptor layout for {task}")
        if features.shape != (len(frame), sum(spec["synbo_dims"])) or not np.isfinite(features).all():
            raise ValueError(f"Invalid SynBO feature matrix for {task}")
        features = features[:, np.any(features != features[0], axis=0)]
        if features.shape[1] != frozen["varying_columns"]:
            raise ValueError(f"Unexpected nonconstant feature count for {task}")
    return frame, features, config, positions, starts


def result_directory(output, protocol, task, seed):
    return output / "runs" / protocol / task / SLUG / f"seed_{seed:02d}"


def work(gpu, jobs, updates, reference, output, design):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    task_cache = {}
    initial_sizes = tuple((p, spec["initial"]) for p, spec in design["protocols"].items())
    for job in iter(jobs.get, None):
        protocol, task, seed = job
        destination = result_directory(output, protocol, task, seed)
        if (destination / "result.json").is_file():
            updates.put((job, "reused", ""))
            continue
        try:
            spec = design["tasks"][task]
            frozen = design.get("tabpfn_frozen_features", {}).get(task)
            if task not in task_cache:
                task_cache[task] = load_task(
                    reference, task, spec, frozen, quantile=design["target_quantile"],
                    initial_sizes=initial_sizes, sample_by_choice=design.get("sample_by_choice", False),
                )
            frame, features, config, positions, starts = task_cache[task]
            start_ids = starts[str(seed)][protocol]
            size = design["protocols"][protocol]["batch"]
            threshold = spec["threshold"]
            wide_input = frozen is not None and features.shape[1] > V2_FEATURE_LIMIT
            model = TabPFNRegressor.create_default_for_version(
                ModelVersion.V2, device="cuda:0", n_estimators=N_ESTIMATORS, random_state=seed,
                ignore_pretraining_limits=wide_input,
            )
            started = time.perf_counter()
            trace = run_round(
                model, frame, features, config, [positions[i] for i in start_ids], seed,
                design["budget"], CHUNK_SIZE, batch_size=size, stop_threshold=threshold,
            )
            trace = trace.rename(columns={"sample_index": "candidate_id", "n_experiments": "batch_end", config.objective: "outcome"})
            trace["experiment"] = np.arange(1, len(trace) + 1)
            trace["best_so_far"] = trace["outcome"].cummax()
            hit = bool((trace["outcome"] >= threshold).any())
            result = dict(
                protocol=protocol, task=task, method=METHOD, seed=seed, initial_ids=start_ids,
                threshold=threshold, batch_size=size, status="success" if hit else "budget_exhausted",
                success=hit, experiments=len(trace), restricted_cost=len(trace),
                selection_seconds=time.perf_counter()-started,
            )
            if frozen is not None:
                result["frozen_features"] = frozen
                result["ignore_pretraining_limits"] = wide_input
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temp:
                staged = Path(temp) / "run"
                staged.mkdir()
                trace.to_csv(staged / "trajectory.csv", index=False)
                (staged / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                staged.rename(destination)
            updates.put((job, "done", f"{len(trace)} experiments, {result['selection_seconds']:.1f}s"))
        except Exception:
            updates.put((job, "error", traceback.format_exc()))


def run(reference, output, gpu_ids, workers_per_gpu):
    run_design(reference, output, load_design(reference), gpu_ids, workers_per_gpu)


def run_design(reference, output, design, gpu_ids, workers_per_gpu):
    task_order = sorted(design["tasks"], key=lambda task: {"Suzuki": 0, "CHA": 1}.get(task, 2))
    campaigns = [(protocol, task, seed) for task in task_order for seed in design["seeds"] for protocol in design["protocols"]]
    jobs = [job for job in campaigns if not (result_directory(output, *job) / "result.json").is_file()]
    if not jobs:
        print(f"All {len(campaigns)} campaigns are already present", flush=True)
        return
    context = mp.get_context("spawn")
    pending, updates = context.Queue(), context.Queue()
    workers = [context.Process(target=work, args=(gpu, pending, updates, reference, output, design))
               for gpu in gpu_ids for _ in range(workers_per_gpu)]
    for job in jobs:
        pending.put(job)
    for worker in workers:
        pending.put(None)
        worker.start()
    print(f"Started {len(workers)} workers for {len(jobs)} campaigns; {len(campaigns) - len(jobs)} already present", flush=True)

    errors = []
    received = 0
    while received < len(jobs):
        try:
            job, status, message = updates.get(timeout=10)
        except queue.Empty:
            if not any(worker.is_alive() for worker in workers):
                break
            continue
        received += 1
        if status == "error":
            errors.append(job)
            print(job, message, file=sys.stderr, flush=True)
        elif received <= 8 or received % 25 == 0:
            print(f"{received}/{len(jobs)} {job} {status} {message}", flush=True)
    for worker in workers:
        worker.join()
    if errors or received != len(jobs) or any(worker.exitcode for worker in workers):
        raise RuntimeError(f"Failed campaigns: {errors}. Received {received}/{len(jobs)} outcomes.")


if __name__ == "__main__":
    reference_path, output_path = (Path(arg).resolve() for arg in sys.argv[1:3])
    run(reference_path, output_path, os.environ.get("TABPFN_BENCH_GPUS", "0,1,2,3").split(","),
        int(os.environ.get("TABPFN_BENCH_WORKERS_PER_GPU", "3")))
