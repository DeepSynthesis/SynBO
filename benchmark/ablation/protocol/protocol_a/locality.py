"""Recompute held-out response locality with the kernel used in the new ablations."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
import torch

import replay_study as study
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.sg_model import HCGPSurrogateModel

SIZES = (2, 10, 20, 50, 100)
ORDERS = (0, 1, 2, 3)
ROOT = study.HERE / "locality_runs"
REPEATS = 50
PAIRS = 100_000


def design(n, seed):
    rng = np.random.default_rng(20261125 + seed)
    rows = rng.permutation(n)
    holdout = rows[max(SIZES):]
    m = len(holdout)
    offsets = np.cumsum(np.r_[0, np.arange(m-1, 0, -1, dtype=np.int64)])
    index = rng.choice(int(offsets[-1]), size=PAIRS, replace=False)
    left = np.searchsorted(offsets, index, side="right")-1
    right = left + 1 + index - offsets[left]
    assert np.all(left < right) and right.max() < m
    return rows[:max(SIZES)], holdout[left], holdout[right]


def score(model, task, left, right, truth, order):
    kernel = model.covar_module.base_kernel
    left_codes, right_codes = task["codes"][left], task["codes"][right]
    if order == 0:
        scales = kernel.lengthscale.flatten().split([a.shape[1] for a in task["arrays"]])
        squared = np.zeros(len(left))
        for j, (a, scale) in enumerate(zip(task["arrays"], scales, strict=True)):
            block = torch.as_tensor(a, dtype=torch.double) / scale
            table = torch.cdist(block, block, compute_mode="donot_use_mm_for_euclid_dist").square().numpy()
            squared += table[left_codes[:, j], right_codes[:, j]]
        radius = np.sqrt(5*squared)
        similarity = (1+radius+radius**2/3)*np.exp(-radius)
    else:
        from math import comb
        rank = kernel.max_order
        terms = [np.ones(len(left))] + [np.zeros(len(left)) for _ in range(rank)]
        for j, (a, component) in enumerate(zip(task["arrays"], kernel.component_kernels, strict=True)):
            block = torch.as_tensor(a, dtype=torch.double)
            table = component.forward(block, block).to_dense().numpy()
            vals = table[left_codes[:,j], right_codes[:,j]]
            for r in range(min(rank,j+1),0,-1):
                terms[r] += vals*terms[r-1]
        similarity = sum(kernel.order_masses[r-1].item()*terms[r]/comb(len(task["arrays"]),r)
                         for r in range(1,rank+1))
    x = torch.as_tensor(study.bench.assemble_descriptors(task,left[:12]), dtype=torch.double)
    z = torch.as_tensor(study.bench.assemble_descriptors(task,right[:12]), dtype=torch.double)
    norm = (kernel(x,x,diag=True)*kernel(z,z,diag=True)).sqrt()
    np.testing.assert_allclose(similarity[:12], (kernel(x,z,diag=True)/norm).numpy(), rtol=1e-7, atol=1e-9)
    value = float(pearsonr(similarity,truth).statistic)
    assert np.isfinite(value)
    return value


def evaluate(job):
    case, seed = job
    dest = ROOT / case / f"{seed:03}.csv"
    if dest.exists():
        return
    task = study.TASKS[case]["chem"]
    train, left, right = design(len(task["codes"]), seed)
    differences = -np.abs(task["outcomes"][left] - task["outcomes"][right])
    dims = [a.shape[1] for a in task["arrays"]]
    rows = []
    with TemporaryDirectory() as directory:
        for size in SIZES:
            ids = train[:size]
            x = torch.as_tensor(study.bench.assemble_descriptors(task, ids), dtype=torch.double)
            y = StandardScaler().fit_transform(task["outcomes"][ids])
            for order in ORDERS:
                if order > len(dims):
                    continue
                for objective in range(y.shape[1]):
                    torch.manual_seed(20261125 + 1000*seed + size)
                    klass = HCGPSurrogateModel if order else study.controls.variant("flat_chem", [])
                    gp = klass(device=torch.device("cpu"), num_dims=sum(dims), descriptor_dims=dims, max_order=max(1,order))
                    gp._geometry = LibraryGeometry.from_codes(task["arrays"], task["codes"])
                    obs = torch.as_tensor(y[:,objective:objective+1], dtype=torch.double)
                    with study.bench.native_fit_retries(Path(directory), size):
                        gp.fit(x, obs)
                    with torch.no_grad():
                        r = score(gp.model, task, left, right, differences[:,objective], order)
                    rows.append(dict(task=case, split=seed, n=size, order=order, objective=objective, r=r))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cases = os.environ.get("FIG4_CASES", ",".join(study.CASES)).split(",")
    for case in cases:
        study.TASKS[case] = study.inputs(case)
    jobs = [(case,s) for s in range(1,REPEATS+1) for case in cases if not (ROOT/case/f"{s:03}.csv").exists()]
    with ProcessPoolExecutor(int(os.environ.get("FIG4_WORKERS","24")), mp_context=multiprocessing.get_context("fork")) as pool:
        for n, _ in enumerate(pool.map(evaluate, jobs), 1):
            if n%10==0 or n==len(jobs):
                print(f"Completed {n}/{len(jobs)} locality splits", flush=True)
