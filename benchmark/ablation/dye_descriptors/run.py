"""Replay the published dye Protocol A with alternative input blocks and unchanged SynBO."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from base64 import b64decode, b64encode
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from prepare import BASE, FEATURES, HERE, REFERENCE

sys.path.insert(0, str(BASE / "runners/library_comparison"))
import common

ARMS = ("onehot", "rdkit")
RUNS = HERE / "runs"


def load_tasks(arms):
    common.ROOT = REFERENCE
    original = common.Task("dye_lasers")
    tasks = {}
    for arm in arms:
        task = copy(original)
        task.blocks = []
        for factor, levels in zip(original.meta["factors"], original.meta["levels"]):
            if arm == "onehot":
                block = np.eye(len(levels))
            else:
                table = pd.read_csv(FEATURES / f"{arm}_{factor}.csv", index_col="smiles").loc[levels]
                block = StandardScaler().fit_transform(table)
            assert np.isfinite(block).all() and len(np.unique(block, axis=0)) == len(levels)
            task.blocks.append(np.ascontiguousarray(block))
        tasks[arm] = task
    return tasks


def initialize(device_counter, devices):
    with device_counter.get_lock():
        gpu_id = devices[device_counter.value % len(devices)]
        device_counter.value += 1
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["SYNBO_DYE_FUSED"] = "1"
    import torch
    torch.set_num_threads(1)


def run_one(arm, seed):
    import random
    import torch
    from gpu import build
    path = RUNS / arm / f"{seed:03d}.json"
    if path.exists():
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    task = TASKS[arm]
    ids = task.meta["starts"][seed-1][:]
    checkpoint = path.with_suffix(".checkpoint")
    with tempfile.TemporaryDirectory(prefix="dye-hcgp-") as directory:
        proposal = None
        weights = Path(directory) / "hcgp_warm_start.pt"
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            assert state["ids"][:2] == ids
            ids = state["ids"]
            proposal = build(task, "synbo", seed, Path(directory))
            if state["weights"] is not None:
                weights.write_bytes(b64decode(state["weights"]))
        while not task.eligible[ids].any() and len(ids) < 100:
            if proposal is None:
                proposal = build(task, "synbo", seed, Path(directory))
            batch = list(map(int, proposal(ids)))
            assert len(batch) == 2 and len(set(ids + batch)) == len(ids) + 2
            assert min(batch) >= 0 and max(batch) < task.n
            ids.extend(batch)
            saved = b64encode(weights.read_bytes()).decode("ascii") if weights.exists() else None
            common.dump(checkpoint, dict(ids=ids, weights=saved))
    common.dump(path, dict(arm=arm, seed=seed, ids=ids))
    checkpoint.unlink(missing_ok=True)
    print(arm, seed, len(ids), flush=True)


def main():
    import torch
    torch.set_num_threads(1)
    global TASKS
    arms = sys.argv[1:] or list(ARMS)
    if not set(arms) <= set(ARMS):
        raise ValueError(arms)
    TASKS = load_tasks(arms)
    devices = list(map(int, os.environ.get("DYE_GPUS", "0,1,2,3").split(",")))
    workers = int(os.environ.get("DYE_WORKERS", "16"))
    ctx = mp.get_context("fork")
    jobs = []
    for arm in arms:
        (RUNS / arm).mkdir(parents=True, exist_ok=True)
    for seed in range(1, 101):
        for arm in arms:
            if not (RUNS / arm / f"{seed:03d}.json").exists():
                jobs.append((arm, seed))
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=initialize,
                             initargs=(ctx.Value("i", 0), devices)) as pool:
        work = [pool.submit(run_one, *job) for job in jobs]
        for future in as_completed(work):
            future.result()


if __name__ == "__main__":
    main()
