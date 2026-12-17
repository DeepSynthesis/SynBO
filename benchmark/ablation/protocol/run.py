"""Replay each HCGP component study arm until its first on-target batch."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "optimization"
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP / "runners"))
import run_order3_ablation as bench
from synbo.algorithm.sg_model import HCGPSurrogateModel

CASES = ("Suzuki", "CHA")
ARMS = ("full", "main_only", "fixed_order_mass", "fixed_lengthscales", "random")
SEEDS = range(1, 51)
Q = 2
ORIGINAL_BUDGET = 20
REFERENCE_BUDGET = 100
REFERENCE = bench.CROSS_REF / "reference"
TASKS = {}


def prepare(case):
    task = bench.load_task(case)
    spec = json.loads((REFERENCE / "config.json").read_text())["tasks"][case]
    inputs = REFERENCE / "inputs" / case
    candidates = pd.read_csv(inputs / "candidates.csv").set_index("candidate_id")
    dataset = spec["dataset"]
    raw_path = EXP.parent / "datasets" / dataset / f"{dataset}.csv"
    raw = pd.read_csv(raw_path).set_index("index")
    if not raw.index.is_unique or not candidates.index.is_unique:
        raise ValueError(f"Nonunique candidate IDs in {case}")
    raw = raw.loc[candidates.index]
    cols = spec["factors"] + [spec["target"]]
    pd.testing.assert_frame_equal(raw[cols], candidates[cols], check_exact=True)
    if candidates[spec["factors"]].duplicated().any():
        raise ValueError("Repeated condition tuple in candidate library")
    measured = raw["missing_data"].eq("no").to_numpy() if case == "Suzuki" else np.ones(len(raw), dtype=bool)
    candidates = candidates.loc[measured]
    task["codes"] = task["codes"][measured]
    task["outcomes"] = task["outcomes"][measured]
    y = task["outcomes"][:, 0]
    np.testing.assert_array_equal(y, candidates[spec["target"]])
    if not np.isfinite(y).all() or not all(np.isfinite(a).all() for a in task["arrays"]):
        raise ValueError("Nonfinite input")
    task["candidate_ids"] = candidates.index.to_numpy()
    task["threshold"] = float(np.quantile(y, 0.995))
    # Protocol A stores public candidate IDs. Suzuki IDs start at one.
    starts = {}
    for seed in SEEDS:
        positions = candidates.index.get_indexer(task["starts"][str(seed)]["A"])
        if len(np.unique(positions)) != Q or len(positions) != Q or min(positions) < 0:
            raise ValueError(f"Invalid starting pair in {case}, seed {seed}")
        starts[seed] = positions.tolist()
    task["starts"] = starts
    files = [raw_path, inputs / "candidates.csv", inputs / "initial_ids.json"]
    descriptors = spec["descriptors"]
    if case == "Suzuki":
        descriptors = dict.fromkeys(spec["factors"], "dft")
        files.extend(raw_path.parent / "descriptors" / f"{factor}_dft.csv" for factor in spec["factors"])
    else:
        files.append(inputs / "synbo_features.npz")
    info = dict(target=spec["target"], factors=spec["factors"], descriptors=descriptors,
                scaling="zscore", dimensions=[block.shape[1] for block in task["arrays"]], candidates=len(y),
                excluded_missing=int((~measured).sum()), optimum=float(max(y)), threshold=task["threshold"],
                qualifying=int((y >= task["threshold"]).sum()))
    return task, info, files


def audited_model(arm, audit):
    class StudyHCGP(HCGPSurrogateModel):
        def _build_covar_module(self):
            cov = super()._build_covar_module()
            kernel = cov.base_kernel
            self.frozen = {}
            for name, param in kernel.named_parameters():
                freeze_mass = arm == "fixed_order_mass" and name == "raw_order_decay"
                freeze_length = arm == "fixed_lengthscales" and name.endswith(".raw_lengthscale")
                if freeze_mass or freeze_length:
                    param.requires_grad_(False)
                    self.frozen[name] = param.detach().clone()
            expected = {"fixed_order_mass": 1, "fixed_lengthscales": len(self.descriptor_dims)}
            if len(self.frozen) != expected.get(arm, 0):
                raise ValueError("Unexpected frozen parameter set")
            return cov

        def fit(self, train_x, train_y):
            super().fit(train_x, train_y)
            kernel = self.model.covar_module.base_kernel
            for name, initial in self.frozen.items():
                fitted = kernel.get_parameter(name)
                if fitted.requires_grad or not torch.equal(fitted, initial.to(fitted)):
                    raise ValueError(f"Frozen parameter changed during fit: {name}")
            masses = kernel.order_masses.detach().tolist()
            if len(masses) != (1 if arm == "main_only" else 2):
                raise ValueError("Unexpected maximum interaction order")
            audit.append(masses[1] if len(masses) == 2 else 0.)

    return StudyHCGP


def campaign(job):
    case, seed, arm = job
    task = TASKS[case]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ids = task["starts"][seed].copy()
    audit = []
    retries = 0
    target = task["outcomes"][:, 0] >= task["threshold"]
    if arm == "random":
        available = np.setdiff1d(np.arange(len(task["codes"])), ids)
        # Keep the previous 20-observation stream, then uniformly shuffle what's left.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 20261123]))
        first = rng.choice(available, ORIGINAL_BUDGET - Q, replace=False)
        rest = rng.permutation(np.setdiff1d(available, first))
        sequence = np.concatenate((ids, first, rest))
        first_position = int(np.flatnonzero(target[sequence])[0])
        ids = sequence[:(first_position // Q + 1) * Q].tolist()
    else:
        order = 1 if arm == "main_only" else 2
        with TemporaryDirectory() as temp, patch.object(bench, "HCGPSurrogateModel", audited_model(arm, audit)):
            while not target[ids[-Q:]].any():
                torch.manual_seed(seed)
                batch = bench.propose_single(task, ids, Q, seed, order, Path(temp), torch.device("cpu"))
                if len(batch) != Q or set(batch).intersection(ids) or len(set(batch)) != Q:
                    raise ValueError(f"Invalid proposed batch: {job}")
                ids.extend(batch)
            retry_log = Path(temp) / "fit_retries.txt"
            if retry_log.exists():
                retries = len(retry_log.read_text().splitlines())
        if len(audit) != (len(ids) - Q) // Q:
            raise RuntimeError("Incomplete fit audit")
    return pd.DataFrame(dict(dataset=case, seed=seed, arm=arm, batch=np.arange(len(ids)) // Q,
                             position=np.arange(1, len(ids) + 1), candidate_id=task["candidate_ids"][ids],
                             yield_pct=task["outcomes"][ids, 0],
                             order2_mass=np.repeat([np.nan] + audit, Q) if audit else np.nan)), retries


def main():
    torch.set_num_threads(1)
    workers = int(os.environ.get("SYNBO_STUDY_WORKERS", min(20, len(os.sched_getaffinity(0)))))
    out = Path(os.environ.get("SYNBO_STUDY_OUT", HERE / "results"))
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    sources = [REFERENCE / "config.json", Path(bench.__file__), Path(__file__),
               ROOT / "src/synbo/algorithm/hc_kernel.py", ROOT / "src/synbo/algorithm/sg_model.py",
               ROOT / "src/synbo/algorithm/bo_core.py", ROOT / "src/synbo/algorithm/acq_function.py"]
    for case in CASES:
        TASKS[case], info[case], files = prepare(case)
        sources.extend(files)
    protocol = dict(
        datasets=info, seeds=list(SEEDS), reference_design="A", batch_size=Q, initial_size=Q,
        stopping_rule="stop after completing the first batch with an outcome >= the dataset threshold",
        reporting_budgets=[ORIGINAL_BUDGET, REFERENCE_BUDGET],
        models=dict(full="native HCGP, orders 1+2", main_only="HCGP order 1",
                    fixed_order_mass="freeze raw_order_decay at native initialization, exp(-1) decay",
                    fixed_lengthscales="freeze all block ARD lengthscales at native initialization",
                    random="uniform without replacement from remaining measured candidates"),
        acquisition="native qLogEI, 128 Sobol samples, seed equals campaign seed",
        primary="mean actual experiments through the first successful batch, including initialization",
        secondary="at each reporting budget B, report mean min(first-hit batch cost, B) and hit count",
        contrasts="ablation minus full, paired by dataset and seed",
        inference="paired percentile bootstrap of mean differences (20000 resamples, seed 20261123), "
                  "two-sided exact Pratt signed-rank test, Holm across six primary ablation contrasts",
        device="CPU float64", workers=workers, threads_per_worker=1,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=sys.version.split()[0],
        packages={pkg: version(pkg) for pkg in ("synbo", "torch", "botorch", "gpytorch", "numpy",
                                               "pandas", "scipy", "scikit-learn")},
        sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
    )
    jobs = [(ds, s, a) for s in SEEDS for ds in CASES for a in ARMS]
    frames = []
    retries = 0
    # Linux fork shares the validated read-only candidate tables across CPU workers.
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = {pool.submit(campaign, job): job for job in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            try:
                frame, count = future.result()
            except Exception as exc:
                raise RuntimeError(f"Campaign failed: {futures[future]}") from exc
            frames.append(frame)
            retries += count
            if n % 25 == 0:
                print(f"Completed {n}/{len(jobs)} campaigns", flush=True)
    trace = pd.concat(frames, ignore_index=True).sort_values(["dataset", "seed", "arm", "position"])
    prefix_path = HERE / "results/trajectories.csv"
    old = pd.read_csv(prefix_path)
    keys = ["dataset", "seed", "arm", "position"]
    prefix = trace.loc[trace.position <= ORIGINAL_BUDGET, keys + ["candidate_id", "yield_pct"]]
    old = old.set_index(keys).loc[pd.MultiIndex.from_frame(prefix[keys])]
    np.testing.assert_array_equal(prefix[["candidate_id", "yield_pct"]], old[["candidate_id", "yield_pct"]])
    protocol["verified_original_prefix_rows"] = len(prefix)
    protocol["original_trace_sha256"] = hashlib.sha256(prefix_path.read_bytes()).hexdigest()
    dest = out / "target_trajectories.csv"
    tmp = dest.with_suffix(".tmp")
    trace.to_csv(tmp, index=False)
    tmp.replace(dest)
    bench.write_json(out / "protocol.json", protocol)
    print(f"Wrote {len(frames)} campaigns, {retries} fits needed extended retries.", flush=True)


if __name__ == "__main__":
    main()
