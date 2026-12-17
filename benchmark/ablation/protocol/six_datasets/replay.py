"""Six-dataset paired replay of native vs. frozen HCGP block lengthscales."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as previous
from synbo.algorithm import bo_core

bench = previous.bench
DATA = previous.EXP.parent / "datasets"
RESULTS = HERE / "results"
BH = tuple(f"BH{i}" for i in range(1, 6))
CPU = (*BH, "Ir-Br")
GPU = ("dye_lasers", "TrpB")
CASES = (*BH, "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers")
ARMS = ("full", "fixed_lengthscales")
SEEDS = previous.SEEDS
TASKS = {}
DEVICE = torch.device("cpu")
CODE = [Path(__file__), Path(previous.__file__), Path(bench.__file__),
        bench.HERE / "library_comparison/fused_logehvi.py",
        *(previous.ROOT / "src/synbo/algorithm" / n for n in
          ("sg_model.py", "bo_core.py", "acq_function.py", "hc_kernel.py"))]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(case):
    if case in previous.CASES:
        task, info, files = previous.prepare(case)
        task["hit_mask"] = task["outcomes"][:, 0] >= info["threshold"]
        info["initial_and_batch_size"] = 2
        return task, info, files
    task = bench.load_task(case)
    files = []
    q = 5 if case in GPU else 2
    if case in GPU:
        directory = bench.library_input_directory(case)
        raw_path = DATA / case / f"{case}.csv"
        raw = pd.read_csv(raw_path)
        meta = json.loads((directory / "design.json").read_text())
        cols = meta["objectives"]
        np.testing.assert_array_equal(raw[cols], task["outcomes"])
        np.testing.assert_array_equal(raw["index"], np.arange(len(raw)))
        for i, factor in enumerate(meta["factors"]):
            levels = np.asarray(meta["levels"][i])
            np.testing.assert_array_equal(levels[task["codes"][:, i]], raw[factor].astype(str))
        ids = pd.Index(raw["index"])
        columns = meta["factors"]
        files += [raw_path, directory / "design.json", directory / "inputs.npz"]
        if case == "TrpB":
            threshold = task["threshold"]
            np.testing.assert_allclose(threshold, raw.fitness.quantile(.995))
            hit = raw.fitness.ge(threshold).to_numpy()
        else:
            threshold = "peak_score > 0.67 AND spectral_overlap < 0.20 AND fluo_rate > 0.16 (same row)"
            hit = ((raw.peak_score > .67) & (raw.spectral_overlap < .20) & (raw.fluo_rate > .16)).to_numpy()
    else:
        is_bh = case in BH
        ref = previous.REFERENCE if is_bh else bench.IR_REF
        directory = ref / "inputs" / (case if is_bh else "IR")
        cfg = json.loads((ref / "config.json").read_text())
        cand = pd.read_csv(directory / "candidates.csv")
        ids = pd.Index(cand.candidate_id)
        files += [ref / "config.json", directory / "candidates.csv", directory / "initial_ids.json"]
        if is_bh:
            cfg = cfg["tasks"][case]
            columns, cols = cfg["factors"], [cfg["target"]]
            path = DATA / "B-H_HTE/B-H_HTE.csv"
            raw = pd.read_csv(path).iloc[cand.source_local_row].reset_index(drop=True)
            files += [path] + [bench.BH_DESC_DIR / f"{c}_dft.csv" for c in columns]
        else:
            columns, cols = ["CN", "NN"], ["rate_constant"]
            path = DATA / "Iridium_dehalo/source/ir_dehalogenation_1152_verified.csv"
            raw = pd.read_csv(path).rename(columns={"Rate Constants": "rate_constant"})
            files += [path, directory / "synbo_features.npz"]
        np.testing.assert_array_equal(raw[columns], cand[columns])
        np.testing.assert_allclose(raw[cols], task["outcomes"], rtol=0, atol=1e-12)
        threshold = task["threshold"]
        np.testing.assert_allclose(threshold, raw[cols[0]].quantile(.995 if is_bh else .999))
        hit = raw[cols[0]].ge(threshold).to_numpy()
    if raw[columns].duplicated().any() or not ids.is_unique or not hit.any():
        raise ValueError(f"Invalid library for {case}")
    np.testing.assert_array_equal(hit, task["hit_mask"])
    starts = {}
    for seed in SEEDS:
        start = ids.get_indexer(task["starts"][str(seed)]["B" if q == 5 else "A"])
        if min(start) < 0 or len(start) != q or len(set(start)) != q:
            raise ValueError(f"Invalid initial design in {case}, seed {seed}")
        starts[seed] = start.tolist()
    task.update(starts=starts, candidate_ids=ids.to_numpy())
    info = dict(initial_and_batch_size=q, threshold=threshold, candidates=len(ids), qualifying=int(hit.sum()),
                objectives=cols, factors=columns, dimensions=[a.shape[1] for a in task["arrays"]])
    return task, info, files


def load_cases(cases):
    for case in cases:
        task, info, files = prepare(case)
        hashes = {str(p.relative_to(previous.ROOT)): sha(p) for p in CODE + files}
        # Raw inputs and implementation identify the resumable per-campaign cache.
        key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("SYNBO_SIX_CACHE", "/tmp/synbo_six_lengthscale")) / case / key
        TASKS[case] = (task, info, hashes, cache)


def validate_ids(case, seed, ids):
    task, info, _, _ = TASKS[case]
    q = info["initial_and_batch_size"]
    if len(ids) < q or len(ids) % q or len(set(ids)) != len(ids):
        raise ValueError("Invalid campaign length or duplicate candidate")
    if min(ids) < 0 or max(ids) >= len(task["codes"]) or ids[:q] != task["starts"][seed]:
        raise ValueError("Out-of-bounds candidate or mismatched start")
    hit = np.flatnonzero(task["hit_mask"][ids])
    if not len(hit) or (hit[0] // q + 1) * q != len(ids):
        raise ValueError("Campaign did not stop at first on-target batch")
    return int(hit[0]) + 1


def replay(job):
    case, seed, arm = job
    task, info, _, cache = TASKS[case]
    dest = cache / f"{arm}_{seed}.json"
    if dest.exists():
        validate_ids(case, seed, json.loads(dest.read_text())["positions"])
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    q = info["initial_and_batch_size"]
    ids = task["starts"][seed].copy()
    fits = []
    study_model = previous.audited_model(arm, fits)
    with TemporaryDirectory() as folder, ExitStack() as ctx:
        ctx.enter_context(patch.object(bench, "HCGPSurrogateModel", study_model))
        ctx.enter_context(patch.object(bo_core, "HCGPSurrogateModel", study_model))
        propose = bench.propose_dye if case == "dye_lasers" else bench.propose_single
        while not task["hit_mask"][ids[-q:]].any():
            torch.manual_seed(seed)
            batch = propose(task, ids, q, seed, 2, Path(folder), DEVICE)
            if len(batch) != q or len(set(batch)) != q or set(ids).intersection(batch):
                raise ValueError(f"Invalid batch in {job}")
            ids.extend(batch)
    if len(fits) != (len(ids) // q - 1) * task["outcomes"].shape[1]:
        raise ValueError(f"Wrong number of audited GP fits in {job}")
    validate_ids(case, seed, ids)
    bench.write_json(dest, dict(positions=ids, audited_fits=len(fits)))


def init_worker(device):
    global DEVICE
    torch.set_num_threads(1)
    DEVICE = torch.device(device)
    if DEVICE.type == "cuda":
        torch.cuda.set_device(DEVICE)


def main():
    torch.set_num_threads(1)
    gpu = os.environ.get("SYNBO_SIX_STAGE", "cpu") == "gpu"
    cases = GPU if gpu else CPU
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if gpu else ["cpu"]
    if not devices:
        raise RuntimeError("GPU stage requires CUDA")
    load_cases(cases)
    workers = int(os.environ.get("SYNBO_SIX_WORKERS", 2 if gpu else 20))
    with ExitStack() as ctx:
        # Fork only from a CPU parent. Device discovery uses the NVML CUDA check.
        pools = [ctx.enter_context(ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"),
                  initializer=init_worker, initargs=(device,))) for device in devices]
        futures = {}
        for seed in SEEDS:
            for arm in ARMS:
                for case in cases:
                    job = (case, seed, arm)
                    future = pools[len(futures) % len(pools)].submit(replay, job)
                    futures[future] = job
        for n, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                raise RuntimeError(f"Failed campaign {futures[future]}") from exc
            if n % 10 == 0:
                print(f"Completed {n}/{len(futures)}; last {futures[future]}", flush=True)


if __name__ == "__main__":
    main()
