"""Validate the Hamming limit, then run the descriptor BODi attainment benchmark."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler
import torch

import run_bodi as origin


REPO = origin.RESULTS.parents[2]
OUTPUT = origin.RESULTS / "bodi_descriptors_attainment_20261121"
METHOD = "BODi"
ORIGIN_METHOD = "BODi-origin"
DESCRIPTOR_WEIGHT = 0.5
# Float64 matrix hashes from the frozen SynBO B-H task archive.
BH_MATRICES = {
    "BH1": "8d735cfde6cb991bc573e3346bb0efd41426d1c346170d0eddc95de9830351b5",
    "BH2": "aa83c3d4bbb42d92fe508e5e03e1edb660739b75f7bda8bcf8c6b40a29fb0544",
    "BH3": "5398a0b2b615383cb29c9616b767c1caa1070340fdfa1827133580fa11910c32",
    "BH4": "dc87cf04ad60877d309263c4a5d493d614cfaf39b686f80911b9481847c66818",
    "BH5": "2033e51e15d4491a4c4e2acfc341e1d57824eaec24f3581ee7f78036a396c6f5",
}
DESCRIPTORS = {"B-H": "DFT", "Suzuki": "RDKit", "CHA": "DFT with numeric concentration and temperature",
               "Ir-Br": "Mordred 2D"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def category_features(name, task, design):
    hte = name != "IR"
    reference = (origin.HTE if hte else origin.IR) / "reference"
    dims = tuple(design["hte_config"]["tasks"][name]["synbo_dims"] if hte else design["ir_config"]["descriptor_dims"])
    codes = task.codes.numpy().astype(np.intp)
    first = [np.unique(values, return_index=True)[1] for values in codes.T]
    sources = {}
    if name in BH_MATRICES:
        blocks = []
        for factor, levels in zip(task.factors, task.levels):
            path = REPO / f"benchmark/datasets/B-H_HTE/descriptors/{factor}_dft.csv"
            relative = path.relative_to(REPO).as_posix()
            digest = sha256(path)
            assert digest == design["hte_provenance"]["descriptor_sha256"][relative], path
            sources[relative] = digest
            table = pd.read_csv(path, index_col=0)
            assert table.index.is_unique and set(levels).issubset(table.index), factor
            values = table.loc[list(levels)].to_numpy(dtype=np.float64)
            blocks.append(MinMaxScaler().fit_transform(values))
        matrix = np.ascontiguousarray(np.column_stack([block[c] for block, c in zip(blocks, codes.T)]))
        assert hashlib.sha256(matrix.tobytes()).hexdigest() == BH_MATRICES[name], name
    else:
        path = reference / "inputs" / name / "synbo_features.npz"
        digest = sha256(path)
        expected = (design["hte_provenance"]["frozen_features"][name]["sha256"] if hte
                    else design["ir_provenance"]["reference_sha256"]["inputs/IR/synbo_features.npz"])
        assert digest == expected, path
        sources[path.relative_to(REPO).as_posix()] = digest
        with np.load(path) as frozen:
            assert tuple(frozen["dims"]) == dims, name
            matrix = np.ascontiguousarray(frozen["x"], dtype=np.float64)
        blocks = []
        for factor, (values, indices, block) in enumerate(
            zip(codes.T, first, np.split(matrix, np.cumsum(dims)[:-1], axis=1))
        ):
            categories = block[indices]
            assert np.array_equal(categories[values], block), (name, task.factors[factor])
            blocks.append(categories)
    assert matrix.shape == (len(task.ids), sum(dims)) and np.isfinite(matrix).all(), name
    assert tuple(block.shape[1] for block in blocks) == dims, name
    return blocks, dict(
        representation=DESCRIPTORS[task.dataset], factors=list(task.factors), block_dimensions=list(dims),
        matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(), source_sha256=sources,
    )


def distance_tables(blocks, weight):
    """Combine categorical identity with bounded descriptor dissimilarity."""
    if not 0 <= weight <= 1:
        raise ValueError("The descriptor weight must be in [0, 1]")
    tables, scales = [], []
    for block in blocks:
        mismatch = np.ones((len(block), len(block)), dtype=np.float64) - np.eye(len(block))
        squared = cdist(block, block, metric="sqeuclidean")
        positive = squared[squared > 0]
        scale = float(np.median(np.sqrt(positive))) if positive.size else None
        if weight == 0 or scale is None:
            tables.append(mismatch)
        else:
            dissimilarity = -np.expm1(-squared / (2 * scale ** 2))
            tables.append((1 - weight) * mismatch + weight * dissimilarity)
        scales.append(scale)
    return tuple(tables), scales


def descriptor_embedding(codes, category_counts, seed, *, distances):
    dictionary = origin.sample_dictionary(category_counts, seed)
    values = np.zeros((len(codes), len(dictionary)), dtype=np.float64)
    for candidates, anchors, table in zip(codes.numpy().astype(np.intp).T, dictionary.T, distances, strict=True):
        values += table[candidates[:, None], anchors[None, :]]
    return torch.from_numpy(values).div_(len(category_counts))


def campaign_folder(protocol, task, seed):
    return OUTPUT / "runs" / protocol / task / f"seed_{seed:02d}"


def init_worker(tasks, zero, mixed):
    global WORKER_TASKS, ZERO_TABLES, MIXED_TABLES
    WORKER_TASKS, ZERO_TABLES, MIXED_TABLES = tasks, zero, mixed
    origin.init_worker(tasks)


def verify_replay(protocol, name, seed):
    archived = origin.campaign_folder(protocol, name, seed)
    expected = read_json(archived / "result.json")
    archived_trace = pd.read_csv(archived / "trajectory.csv", float_precision="round_trip",
                                 dtype={"dictionary_seed": "Int64"})
    original_embedding = runpy.run_path(str(origin.ORIGIN_SNAPSHOT))["dictionary_embedding"]
    embedding_batches = 0

    def verify_embedding(codes, category_counts, dictionary_seed):
        nonlocal embedding_batches
        actual = descriptor_embedding(codes, category_counts, dictionary_seed, distances=ZERO_TABLES[name])
        assert torch.equal(actual, original_embedding(codes, category_counts, dictionary_seed)), (
            protocol, name, seed, dictionary_seed,
        )
        embedding_batches += 1
        return actual

    trace, result = origin.run_campaign(WORKER_TASKS[name], protocol, seed, embedding=verify_embedding,
                                        method=ORIGIN_METHOD)
    pd.testing.assert_frame_equal(trace.drop(columns="acquisition_score"),
                                  archived_trace.drop(columns="acquisition_score"), check_exact=True)
    scores = trace.acquisition_score.to_numpy(dtype=float)
    archived_scores = archived_trace.acquisition_score.to_numpy(dtype=float)
    np.testing.assert_allclose(scores, archived_scores, rtol=1e-10, atol=1e-10, equal_nan=True)
    assert all(value == expected[key] for key, value in result.items() if key != "method"), (protocol, name, seed)
    assert embedding_batches > 0
    return dict(
        protocol=protocol, task=name, seed=seed, experiments=len(trace), bitwise_equal_embedding_batches=embedding_batches,
        acquisition_max_abs_error=float(np.nanmax(np.abs(scores - archived_scores))),
        origin_trace_sha256=sha256(archived / "trajectory.csv"),
    )


def run_one(protocol, name, seed):
    path = campaign_folder(protocol, name, seed)
    start = time.perf_counter()
    callback = partial(descriptor_embedding, distances=MIXED_TABLES[name])
    trace, result = origin.run_campaign(WORKER_TASKS[name], protocol, seed, embedding=callback, method=METHOD)
    result.update(task=name, descriptor_weight=DESCRIPTOR_WEIGHT, selection_seconds=time.perf_counter() - start)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "run"
        staged.mkdir()
        trace.to_csv(staged / "trajectory.csv", index=False)
        write_json(staged / "result.json", result)
        staged.rename(path)
    return result["experiments"], result["selection_seconds"]


def main():
    tasks, seeds, hashes = origin.load_tasks()
    origin_manifest = read_json(origin.OUTPUT / "provenance.json")
    assert origin_manifest["reference_sha256"] == hashes
    assert sha256(origin.ORIGIN_SNAPSHOT) == origin_manifest["code_sha256"]
    versions = {name: version(name) for name in (*origin_manifest["versions"], "scikit-learn")}
    assert all(versions[k] == v for k, v in origin_manifest["versions"].items())
    design = dict(
        hte_config=read_json(origin.HTE / "reference/config.json"), hte_provenance=read_json(origin.HTE / "provenance.json"),
        ir_config=read_json(origin.IR / "reference/config.json"), ir_provenance=read_json(origin.IR / "provenance.json"),
    )
    zero, mixed, features = {}, {}, {}
    for name, task in tasks.items():
        blocks, metadata = category_features(name, task, design)
        zero[name], _ = distance_tables(blocks, 0)
        mixed[name], scales = distance_tables(blocks, DESCRIPTOR_WEIGHT)
        features[name] = dict(**metadata, median_positive_distances=scales, distance_table_sha256=[
            hashlib.sha256(table.tobytes()).hexdigest() for table in mixed[name]
        ])

    # Start the larger candidate pools early to reduce the final worker tail.
    jobs = [(p, name, seed) for name in sorted(tasks, key=lambda t: -len(tasks[t].ids))
            for p in tasks[name].protocols for seed in seeds]
    replay = []
    for name, task in tasks.items():
        for protocol, (initial, _) in task.protocols.items():
            usable = [seed for seed in seeds if read_json(
                origin.campaign_folder(protocol, name, seed) / "result.json"
            )["experiments"] > initial]
            replay.extend((protocol, name, seed) for seed in usable[:2])
    assert len(replay) == 30 and len(jobs) == 1500
    manifest = dict(
        method=METHOD, descriptor_weight=DESCRIPTOR_WEIGHT, origin_label=ORIGIN_METHOD,
        origin_archive=str(origin.OUTPUT.relative_to(origin.RESULTS)),
        origin_code_sha256=origin_manifest["code_sha256"],
        shared_runner_sha256=sha256(Path(origin.__file__)), runner_sha256=sha256(Path(__file__)),
        reference_sha256=hashes, features=features, versions=versions, seeds=seeds,
        planned_campaigns=len(jobs), dictionary_size=origin.DICTIONARY_SIZE,
        sobol_samples=origin.SOBOL_SAMPLES, acquisition_chunk=origin.ACQUISITION_CHUNK,
        device="cpu", torch_threads_per_worker=1, dictionary_seed="10000 * seed + batch_index",
        distance="(1 - lambda) * categorical_mismatch + lambda * (1 - exp(-squared_distance / (2 * scale**2)))",
        scale="Median positive Euclidean distance between observed levels of each factor, using only descriptors.",
        fallback="Categorical mismatch for factors with no positive descriptor distances.",
        distance_aggregation="Equal mean across factors, with one coordinate per dictionary entry.",
        replay_design="First two archived seeds that have a recommendation batch per task and protocol.",
    )
    workers = int(os.environ.get("BODI_WORKERS", min(48, len(os.sched_getaffinity(0)))))
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance = OUTPUT / "provenance.json"
        if provenance.is_file() and read_json(provenance) != manifest:
            raise ValueError("The output directory already belongs to a different configuration")
        write_json(provenance, manifest)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=init_worker,
                                 initargs=(tasks, zero, mixed)) as pool:
            replay_path = OUTPUT / "lambda0_verification.json"
            if not replay_path.exists():
                futures = [pool.submit(verify_replay, *job) for job in replay]
                checked = [future.result() for future in as_completed(futures)]
                checked.sort(key=lambda row: (row["protocol"], row["task"], row["seed"]))
                write_json(replay_path, dict(
                    descriptor_weight=0, campaigns=len(checked), verified_protocol_tasks=len(replay) // 2,
                    bitwise_equal_embedding_batches=sum(row["bitwise_equal_embedding_batches"] for row in checked),
                    acquisition_max_abs_error=max(row["acquisition_max_abs_error"] for row in checked),
                    exact_trajectory_and_stop=True, shared_runner_sha256=manifest["shared_runner_sha256"],
                    origin_code_sha256=manifest["origin_code_sha256"], replays=checked,
                ))
            verification = read_json(replay_path)
            assert verification["exact_trajectory_and_stop"] and verification["campaigns"] == len(replay)
            assert verification["shared_runner_sha256"] == manifest["shared_runner_sha256"]
            print(f"lambda=0 reproduced {verification['campaigns']} BODi-origin trajectories and "
                  f"{verification['bitwise_equal_embedding_batches']} bitwise equal embeddings.", flush=True)

            pending = [job for job in jobs if not (campaign_folder(*job) / "result.json").is_file()]
            print(f"{METHOD} lambda={DESCRIPTOR_WEIGHT}: {len(pending)}/{len(jobs)} campaigns pending; "
                  f"{workers} workers.", flush=True)
            failed = []
            futures = {pool.submit(run_one, *job): job for job in pending}
            for count, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    experiments, seconds = future.result()
                except Exception:
                    failed.append(job)
                    print(f"Failed: {job}", flush=True)
                    traceback.print_exc()
                    continue
                if count <= 8 or count % 50 == 0 or count == len(pending):
                    print(f"{count}/{len(pending)} {job} {experiments} experiments, {seconds:.1f}s", flush=True)
            if failed:
                raise RuntimeError(f"{len(failed)} failed campaigns: {failed}")


if __name__ == "__main__":
    main()
