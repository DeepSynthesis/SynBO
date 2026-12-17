"""Replay the Figure 4 interventions on the frozen Protocol A candidate libraries."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ablation_controls"))
import replay as controls
from finite_std_attainment import propose as propose_standard
from synbo.algorithm.sg_model import GPSurrogateModel

original = controls.original
bench = original.bench
RESULT = HERE / "results"
CACHE = HERE / "campaigns"
CASES = ("BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA")
FACTORIAL = ("full", "flat_chem", "hc_onehot", "flat_onehot")
STANDARD = ("standard_chem", "standard_onehot")
COMPONENTS = ("main_only", "fixed_order_mass", "bounded_mass", "free_mass", "block_scale")
DESCRIPTORS = ("rdkit", "ligand_qspoc", "qspoc")
TASKS = {}


def arms_for(case):
    return (*FACTORIAL, *STANDARD, *COMPONENTS, "fixed_lengthscales", *(DESCRIPTORS if case == "Suzuki" else ()))


def seeds_for(case):
    return range(1, 101 if case in {"Suzuki", "CHA"} else 51)


def inputs(case):
    if case not in CASES:
        raise ValueError(f"Unknown HTE subtask: {case}")
    frame = pd.read_csv(original.REFERENCE / "inputs" / case / "candidates.csv")
    ids = frame.candidate_id.to_numpy()
    task = bench.load_task(case)
    starts = {int(i): pd.Index(ids).get_indexer(s["A"]).tolist() for i, s in task["starts"].items()}
    np.testing.assert_allclose(np.quantile(task["outcomes"][:, 0], .995), task["threshold"], rtol=0, atol=1e-12)
    if case == "Suzuki":
        assert len(ids) == 4608 and task["hit_mask"].sum() == 24
    assert len(np.unique(ids)) == len(ids) == len(task["codes"])
    for seed in seeds_for(case):
        pair = starts[seed]
        assert len(pair) == len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < len(ids)
    for arr in task["arrays"]:
        assert np.isfinite(arr).all()
    onehot = []
    for j, block in enumerate(task["arrays"]):
        if case == "CHA" and j < 2:
            onehot.append(block)
        else:
            onehot.append(np.eye(len(block)))
    return dict(chem=task, onehot={**task, "arrays": onehot}, starts=starts, ids=ids)


def add_suzuki_descriptors(data):
    sys.path.insert(0, str(HERE.parent / "suzuki_descriptors"))
    import compare as alternatives

    alternatives.prepare()
    original_levels = controls.TASKS["Suzuki"]["chem"]
    row_map = pd.Index(data["ids"]).get_indexer(original_levels["candidate_ids"])
    assert min(row_map) >= 0
    np.testing.assert_array_equal(data["chem"]["codes"][row_map], original_levels["codes"])
    for arm in DESCRIPTORS:
        data[arm] = {**data["chem"], "arrays": alternatives.TASKS[arm]["arrays"]}


def check_trace(case, seed, rows):
    data = TASKS[case]
    assert len(rows) in range(2, 101, 2) and len(rows) == len(set(rows))
    assert rows[:2] == data["starts"][seed] and min(rows) >= 0 and max(rows) < len(data["ids"])
    hits = np.flatnonzero(data["chem"]["hit_mask"][rows])
    assert (len(hits) and 2*(int(hits[0])//2+1)==len(rows)) or (not len(hits) and len(rows)==100)
    return bool(len(hits))


def standard_proposal(ctx, fits):
    native_fit = GPSurrogateModel.fit

    def record_fit(model, x, y):
        result = native_fit(model, x, y)
        fits.append(None)
        return result

    ctx.enter_context(patch.object(GPSurrogateModel, "fit", record_fit))

    def propose(task, rows, q, seed, order, path, device):
        return propose_standard(task, rows, seed, path, device, q)

    return propose


def simulate(job):
    case, seed, arm = job
    data = TASKS[case]
    representation = arm if arm in DESCRIPTORS else ("onehot" if arm.endswith("onehot") else "chem")
    task = data[representation]
    path = CACHE / case / arm / f"{seed:03}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        check_trace(case, seed, saved["rows"])
        return
    torch.set_num_threads(1)
    device = torch.device("cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = data["starts"][seed].copy()
    fits = []
    order = 1 if arm == "main_only" else 2
    klass = (original.audited_model(arm, fits) if arm in {"full","main_only","fixed_order_mass","fixed_lengthscales",*DESCRIPTORS}
             else controls.variant(arm, fits))
    with TemporaryDirectory() as tmp, ExitStack() as ctx:
        ctx.enter_context(patch.object(bench, "HCGPSurrogateModel", klass))
        if arm.startswith("flat_"):
            ctx.enter_context(patch.object(bench, "FiniteHCKernelPosterior", controls.FlatPosterior))
        propose = bench.propose_single
        if arm in STANDARD:
            propose = standard_proposal(ctx, fits)
        while len(rows) < 100 and not task["hit_mask"][rows[-2:]].any():
            torch.manual_seed(seed)
            batch = propose(task, rows, 2, seed, order, Path(tmp), device)
            assert len(batch) == len(set(batch)) == 2 and not set(batch).intersection(rows)
            rows.extend(batch)
    success = check_trace(case, seed, rows)
    assert len(fits) == (len(rows)//2-1) * task["outcomes"].shape[1]
    bench.write_json(path, dict(dataset=case, seed=seed, arm=arm, rows=rows, candidate_ids=data["ids"][rows].tolist(),
                                cost=len(rows), success=success, fits=len(fits)))


def main():
    torch.set_num_threads(1)
    cases = os.environ.get("FIG4_CASES", ",".join(CASES)).split(",")
    subset = os.environ.get("FIG4_ARMS", "").split(",") if os.environ.get("FIG4_ARMS") else None
    workers = int(os.environ.get("FIG4_WORKERS", "8"))
    seed_limit = int(os.environ.get("FIG4_MAX_SEED", "100"))
    for case in cases:
        TASKS[case] = inputs(case)
    if "Suzuki" in cases and (subset is None or set(subset).intersection(DESCRIPTORS)):
        add_suzuki_descriptors(TASKS["Suzuki"])
    jobs = [(c, seed, arm) for seed in range(1,seed_limit+1) for c in cases if seed in seeds_for(c)
            for arm in arms_for(c) if not subset or arm in subset]
    jobs = [j for j in jobs if not (CACHE / j[0] / j[2] / f"{j[1]:03}.json").exists()]
    print(f"{len(jobs)} pending CPU campaigns", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(simulate, job): job for job in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                f.result()
            except Exception as exc:
                raise RuntimeError(f"Failed campaign {futures[f]}") from exc
            if n==1 or n%50==0 or n==len(futures):
                print(f"Finished {n}/{len(futures)}", flush=True)


if __name__ == "__main__":
    main()
