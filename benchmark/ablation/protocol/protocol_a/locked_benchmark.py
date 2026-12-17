"""Run or resume individual Protocol A seeds on the six locked descriptor sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch

import distance_calibrated as protocol

RESULT = protocol.bench.BASE / "comparison_results/locked_protocol_A"
REPRESENTATIONS = {"Suzuki": "dft", "CHA": "dft", "Ir-Br": "Mordred 2D",
                   "TrpB": "Atchley", "dye_lasers": "archived fragment descriptors"}
MODELS = {"synbo": "SynBO", "std": "SynBO-std", "greedy": "Greedy"}


def dataset(case):
    return "B-H" if case.startswith("BH") else case


def seeds(case):
    return range(1, 51 if case.startswith("BH") else 101)


@lru_cache(maxsize=None)
def design(case):
    task, starts = protocol.load_case(case, "native")
    fingerprint = hashlib.sha256()
    for array in (*task["arrays"], task["codes"], task["outcomes"], task["hit_mask"]):
        fingerprint.update(np.ascontiguousarray(array).tobytes())
    return task, starts, fingerprint.hexdigest()


def score(rows, start, targets):
    if len(rows) not in range(2, 101, 2) or len(set(rows)) != len(rows) or list(rows[:2]) != start:
        raise ValueError("Invalid initial conditions, batch size, or repeated candidate")
    if min(rows) < 0 or max(rows) >= len(targets):
        raise ValueError("Candidate outside the frozen library")
    hits = np.flatnonzero(targets[rows])
    first = int(hits[0]) + 1 if hits.size else None
    cost = 2 * ((first + 1) // 2) if first else 100
    if len(rows) != cost:
        raise ValueError("Trajectory does not stop at the end of the first qualifying batch or budget")
    return cost, bool(hits.size)


def validate(record, case, model, seed):
    task, starts, fingerprint = design(case)
    expected = (case, model, seed, REPRESENTATIONS.get(case, "dft"), fingerprint)
    if tuple(record[k] for k in ("task", "method", "seed", "representation", "input_sha256")) != expected:
        raise ValueError(f"Different input or method for {case}/{model}/{seed}")
    if score(record["rows"], starts[seed], task["hit_mask"]) != (record["cost"], record["hit"]):
        raise ValueError(f"Incorrect recorded outcome for {case}/{model}/{seed}")


def run_seed(job):
    case, model, seed, device = job
    path = RESULT / "runs" / case / model / f"{seed:03}.json"
    if path.exists():
        validate(json.loads(path.read_text()), case, model, seed)
        return
    task, starts, fingerprint = design(case)
    started = time.monotonic()
    rows = protocol.campaign(task, starts[seed], model, seed, torch.device(device))
    cost, hit = score(rows, starts[seed], task["hit_mask"])
    record = dict(task=case, method=model, seed=seed, representation=REPRESENTATIONS.get(case, "dft"),
                  input_sha256=fingerprint, rows=rows, cost=cost, hit=hit, seconds=round(time.monotonic()-started, 3))
    protocol.bench.write_json(path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=protocol.CASES)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    requested = args.seeds or seeds(args.case)
    if len(set(requested)) != len(requested) or not set(requested) <= set(seeds(args.case)):
        parser.error("Seeds must be unique and within the frozen dataset design")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    design(args.case)
    jobs = [(args.case, model, seed, args.device) for seed in requested for model in args.models]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for _ in pool.map(run_seed, jobs):
            pass
