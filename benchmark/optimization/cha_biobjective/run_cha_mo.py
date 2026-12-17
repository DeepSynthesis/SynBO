"""Locked Protocol A bi-objective benchmark on CHA (maximize yield, minimize cost).

Evaluates 9 main methods + 2 one-hot ablation arms across the exact 100 frozen
paired starting pairs from locked_protocol_A (init=2, q=2, budget=100) using
full 100-experiment trajectories so simultaneous thresholds, hypervolume
attainment, and scalarized top-0.5% targets are scored identically.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent
REPO = EXP_DIR.parents[1]
PROTO_A_DIR = REPO / "benchmark/ablation/protocol/protocol_a"
TARGET_DIR = EXP_DIR / "runners"
LIB_DIR = TARGET_DIR / "library_comparison"

OUT_ROOT = EXP_DIR / "results/cha_biobjective"
RUNS_DIR = OUT_ROOT / "runs"
INPUTS_DIR = EXP_DIR / "inputs/cha_mo"

CHA_CSV = EXP_DIR.parent / "datasets/CHA_HTE/CHA_HTE.csv"
CHA_REF_DIR = EXP_DIR / "inputs/hte/CHA"

ALL_METHODS = (
    "synbo",
    "std",
    "synbo_oh",
    "std_oh",
    "edbo",
    "bodi",
    "greedy",
    "dragonfly",
    "gryffin",
    "ofat",
    "random",
)

BUDGET = 100
BATCH_SIZE = 2


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, suffix=".tmp") as fh:
        tmp = Path(fh.name)
        try:
            json.dump(payload, fh, allow_nan=False)
            fh.write("\n")
            fh.close()
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink()


def prepare_inputs() -> Path:
    """Freeze locked CHA bi-objective inputs so every Python/conda env loads identically."""
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = INPUTS_DIR / "design.json"
    npz_path = INPUTS_DIR / "inputs.npz"
    if meta_path.exists() and npz_path.exists():
        return meta_path

    raw = pd.read_csv(CHA_CSV)
    cand = pd.read_csv(CHA_REF_DIR / "candidates.csv")
    assert len(raw) == len(cand) == 1728
    assert (raw["index"].to_numpy() == cand["candidate_id"].to_numpy()).all()
    assert np.allclose(raw["yield"].to_numpy(float), cand["yield"].to_numpy(float))

    cfg = json.loads((CHA_REF_DIR.parent / "config.json").read_text())
    factors = cfg["tasks"]["CHA"]["factors"]  # ['concentration', 'temperature', 'base', 'ligand', 'solvent']
    init_ids = json.loads((CHA_REF_DIR / "initial_ids.json").read_text())
    id_index = pd.Index(cand["candidate_id"])
    starts = [id_index.get_indexer(init_ids[str(s)]["A"]).tolist() for s in range(1, 101)]
    assert all(len(st) == 2 and len(set(st)) == 2 and min(st) >= 0 for st in starts)

    z = np.load(CHA_REF_DIR / "synbo_features.npz")
    x_all = z["x"].astype(np.float64)
    dims = z["dims"].tolist()

    arrays, codes, levels_list = [], [], []
    start = 0
    for f, d in zip(factors, dims):
        block = x_all[:, start : start + d]
        vals = cand[f].astype(str)
        levels = sorted(vals.unique().tolist())
        c = pd.Categorical(vals, categories=levels).codes.astype(np.int64)
        table = np.empty((len(levels), d), dtype=np.float64)
        for idx in range(len(levels)):
            rows = np.flatnonzero(c == idx)
            table[idx] = block[rows[0]]
            assert np.allclose(block[rows], table[idx], atol=1e-12, rtol=1e-12)
        arrays.append(np.ascontiguousarray(table))
        codes.append(c)
        levels_list.append(levels)
        start += d
    codes_arr = np.stack(codes, axis=1)

    # One-hot representation: keep numerical concentration & temperature standardized; categorical factors raw 0/1
    oh_arrays = [a if j < 2 else np.eye(len(a), dtype=np.float64) for j, a in enumerate(arrays)]

    y_vals = raw["yield"].to_numpy(dtype=np.float64)
    c_vals = raw["cost"].to_numpy(dtype=np.float64)
    outcomes = np.column_stack([y_vals, c_vals])

    yn = (y_vals - y_vals.min()) / (y_vals.max() - y_vals.min())
    cn = (c_vals.max() - c_vals) / (c_vals.max() - c_vals.min())
    score = yn * cn  # scalarized utility for single-objective-only baselines (consistent with dye_lasers)

    np.savez(
        npz_path,
        codes=codes_arr,
        outcomes=outcomes,
        score=score,
        **{f"block{i}": b for i, b in enumerate(arrays)},
        **{f"oh_block{i}": b for i, b in enumerate(oh_arrays)},
    )
    meta = dict(
        dataset="CHA_MO",
        factors=factors,
        levels=levels_list,
        objectives=["yield", "cost"],
        objective_modes=["max", "min"],
        descriptor_dims=dims,
        rows=len(raw),
        batch_size=BATCH_SIZE,
        budget=BUDGET,
        starts=starts,
        raw_csv_sha256=hashlib.sha256(CHA_CSV.read_bytes()).hexdigest(),
        primary_target="yield >= 85 and cost <= 0.06",
        primary_qualifying=int(((y_vals >= 85.0) & (c_vals <= 0.06)).sum()),
    )
    write_json(meta_path, meta)
    return meta_path


class CHAMOTask:
    """Lightweight container compatible with library_comparison policies."""

    def __init__(self, onehot: bool = False):
        self.name = "CHA_MO"
        self.meta = json.loads((INPUTS_DIR / "design.json").read_text())
        with np.load(INPUTS_DIR / "inputs.npz", allow_pickle=False) as z:
            self.codes = z["codes"].astype(np.int64)
            self.y = z["outcomes"].astype(np.float64)
            self.score = z["score"].astype(np.float64)
            prefix = "oh_block" if onehot else "block"
            self.blocks = [np.ascontiguousarray(z[f"{prefix}{i}"].astype(np.float64)) for i in range(self.codes.shape[1])]
        self.n = len(self.score)
        self.batch_size = BATCH_SIZE
        self.scaled = True  # already locked Z-score continuous / raw 0-1 one-hot

    def features(self, ids) -> np.ndarray:
        return np.column_stack([b[self.codes[ids, k]] for k, b in enumerate(self.blocks)])


# ---------------------------------------------------------------------------
# GPU / PyTorch multi-objective exact-cached policies (SynBO, SynBO-std, EDBO+, BODi, Greedy)
# ---------------------------------------------------------------------------

def _safe_fit_mll(mll):
    import gpytorch
    from botorch.exceptions.errors import ModelFittingError
    from botorch.fit import fit_gpytorch_mll, fit_gpytorch_mll_torch

    try:
        return fit_gpytorch_mll(mll)
    except ModelFittingError:
        try:
            return fit_gpytorch_mll(mll, max_attempts=30)
        except ModelFittingError:
            try:
                with gpytorch.settings.cholesky_jitter(1e-3):
                    return fit_gpytorch_mll(mll, max_attempts=30)
            except ModelFittingError:
                with gpytorch.settings.cholesky_jitter(1e-2):
                    return fit_gpytorch_mll_torch(mll, step_limit=200)


def _make_cached_multi_model(models):
    import torch
    from botorch.models.model import Model
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultitaskMultivariateNormal

    class CachedMultiModel(Model):
        def __init__(self, submodels):
            super().__init__()
            self.submodels = submodels

        @property
        def num_outputs(self):
            return len(self.submodels)

        @property
        def batch_shape(self):
            return torch.Size()

        def posterior(self, X, **kwargs):
            mvns = [m.posterior(X, **kwargs).mvn for m in self.submodels]
            return GPyTorchPosterior(MultitaskMultivariateNormal.from_independent_mvns(mvns))

    return CachedMultiModel(models)


def build_synbo_policy(task: CHAMOTask, method: str, seed: int, folder: Path, device):
    from unittest.mock import patch
    import torch
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
    from botorch.utils.multi_objective.pareto import is_non_dominated

    sys.path.insert(0, str(TARGET_DIR))
    sys.path.insert(0, str(LIB_DIR))
    import run_order3_ablation as bench
    from finite_std_attainment import StandardPosterior
    from synbo.algorithm.acq_function import EHVIAcquisitionFunction
    from synbo.algorithm.bo_core import BayesianOptimizer
    from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
    from synbo.algorithm.outcome import standardize_outcomes
    from synbo.algorithm.sg_model import GPSurrogateModel, HCGPSurrogateModel

    sg = "HCGP" if method in ("synbo", "synbo_oh") else "GP"
    dims = [b.shape[1] for b in task.blocks]
    geom = LibraryGeometry.from_codes(task.blocks, task.codes)
    cpu = torch.device("cpu")
    task_dict = dict(arrays=task.blocks, codes=task.codes)
    warm_path = folder / "hcgp_warm_start.pt"
    if warm_path.exists():
        warm_path.unlink()

    def propose(ids: list[int]) -> list[int]:
        torch.manual_seed(seed)
        remain = remaining_candidates(task.n, ids, seed)
        x_tr = torch.as_tensor(task.features(ids), dtype=torch.double)
        y_np = standardize_outcomes(task.y[ids]) * np.array([1.0, -1.0])
        y_t = torch.as_tensor(y_np, dtype=torch.double)

        bo = BayesianOptimizer(
            random_seed=seed,
            device=cpu,
            sg_model=sg,
            acq_func="EHVI",
            accuracy="medium",
            inter_order=2,
            progress_level=0,
            save_dir=folder,
        )
        warm = bo._load_warmup() if sg == "HCGP" else []
        cached_models, states = [], []
        step_idx = (len(ids) - BATCH_SIZE) // BATCH_SIZE

        with patch("synbo.algorithm.sg_model.fit_gpytorch_mll", _safe_fit_mll):
            for j in range(2):
                if sg == "HCGP":
                    surr = HCGPSurrogateModel(device=cpu, num_dims=sum(dims), descriptor_dims=dims, max_order=2)
                    if j < len(warm):
                        surr.set_init_hparam(warm[j])
                else:
                    surr = GPSurrogateModel(device=cpu, num_dims=sum(dims))
                surr._geometry = geom
                surr.fit(x_tr, y_t[:, j : j + 1])
                if sg == "HCGP":
                    states.append(surr.hparam_state_dict())
                    cache = bench.FiniteHCKernelPosterior(surr.model, task.codes, task.blocks, ids, device)
                else:
                    cache = StandardPosterior(surr.model, task.codes, task.blocks, ids, device)
                if step_idx in (0, 24) and seed <= 3:
                    bench.validate_posterior(surr.model, cache, task_dict, remain, seed + len(ids) + j, device)
                cached_models.append(cache)
        if states:
            bo._save_warmup(states)

        y_dev = y_t.to(device)
        pareto_y = y_dev[is_non_dominated(y_dev)]
        y_min = y_dev.min(dim=0).values
        y_max = y_dev.max(dim=0).values
        ref_point = torch.where((y_max - y_min) > 0, y_min, y_min - 0.1)
        part = NondominatedPartitioning(ref_point=ref_point, Y=pareto_y)
        sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed)
        acq = EHVIAcquisitionFunction(_make_cached_multi_model(cached_models), sampler, ref_point, part, device)
        with torch.no_grad():
            best, _ = acq.optimize_acqf_discrete(
                BATCH_SIZE,
                torch.as_tensor(remain[:, None], device=device, dtype=torch.double),
                max_batch_size=512,
            )
            chosen = best.flatten().long().cpu().tolist()
        del acq, part, cached_models, y_dev, pareto_y
        return chosen

    return propose


def build_edbo_policy(task: CHAMOTask, seed: int, device):
    import torch
    from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf_discrete
    from botorch.sampling.normal import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
    from sklearn.preprocessing import MinMaxScaler

    sys.path.insert(0, str(EXP_DIR / "baselines/edboplus"))
    sys.path.insert(0, str(TARGET_DIR))
    import edbo.plus.model as edbo_model
    from edbo.plus.utils import EDBOStandardScaler
    from finite_std_attainment import StandardPosterior

    edbo_model.tkwargs["device"] = torch.device("cpu")

    def propose(ids: list[int]) -> list[int]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        q = BATCH_SIZE
        train = sorted(ids) if len(ids) == q else sorted(ids[-q:], reverse=True) + sorted(ids[:-q], reverse=True)
        pool = np.setdiff1d(np.arange(task.n), ids)
        if len(ids) > q:
            pool = pool[::-1].copy()
        y = task.y[train].copy()
        y[:, 1] *= -1.0  # minimize cost
        y = EDBOStandardScaler().fit_transform(y)
        yt = torch.as_tensor(y, dtype=torch.double)
        blocks = [MinMaxScaler().fit(b[task.codes[train, j]]).transform(b) for j, b in enumerate(task.blocks)]
        x = torch.as_tensor(np.column_stack([b[task.codes[train, j]] for j, b in enumerate(blocks)]), dtype=torch.double)
        cached = []
        for j in range(2):
            gp, lik = edbo_model.build_and_optimize_model(x, yt[:, j : j + 1])
            stgp = SingleTaskGP(train_X=x, train_Y=yt[:, j : j + 1], covar_module=gp.covar_module, likelihood=lik).eval()
            cached.append(StandardPosterior(stgp, task.codes, blocks, train, device))
        ref = yt.min(dim=0).values.to(device)
        part = NondominatedPartitioning(ref_point=ref, Y=yt.to(device))
        with torch.no_grad():
            sampler = SobolQMCNormalSampler(torch.Size([512]), seed=seed)
            acq = qExpectedHypervolumeImprovement(
                _make_cached_multi_model(cached), ref_point=ref, partitioning=part, sampler=sampler
            )
            best, _ = optimize_acqf_discrete(
                acq,
                q=q,
                choices=torch.as_tensor(pool[:, None], dtype=torch.double, device=device),
                unique=True,
                max_batch_size=256,
            )
        return sorted(best.flatten().long().cpu().tolist(), reverse=True)

    return propose


def build_bodi_policy(task: CHAMOTask, seed: int, device):
    import torch
    from botorch.acquisition import qLogExpectedImprovement
    from botorch.optim import optimize_acqf_discrete
    from botorch.sampling import SobolQMCNormalSampler

    sys.path.insert(0, str(TARGET_DIR))
    sys.path.insert(0, str(LIB_DIR))
    import run_bodi as ref
    from run_bodi_descriptors import DESCRIPTOR_WEIGHT, distance_tables
    from bodi import Posterior

    tables, _ = distance_tables(task.blocks, DESCRIPTOR_WEIGHT)
    tables = [torch.as_tensor(tab, device=device) for tab in tables]
    codes = torch.as_tensor(task.codes, device=device)
    counts = [len(b) for b in task.blocks]

    def propose(ids: list[int]) -> list[int]:
        batch_seed = 10000 * seed + len(ids) // BATCH_SIZE
        anchors = torch.as_tensor(ref.sample_dictionary(counts, batch_seed), device=device)
        x = torch.zeros((task.n, ref.DICTIONARY_SIZE), dtype=torch.double, device=device)
        for j, tab in enumerate(tables):
            x += tab[codes[:, j, None], anchors[None, :, j]]
        x /= len(tables)
        y = torch.as_tensor(task.score[ids], dtype=torch.double)
        model, best = ref.fit_model(x[ids].cpu(), y)
        pool = np.setdiff1d(np.arange(task.n), ids)
        with torch.no_grad():
            cache = Posterior(model, x, ids)
            samp = SobolQMCNormalSampler(torch.Size([ref.SOBOL_SAMPLES]), seed=batch_seed)
            acq = qLogExpectedImprovement(cache, best_f=best.to(device), sampler=samp)
            chosen, _ = optimize_acqf_discrete(
                acq,
                q=BATCH_SIZE,
                choices=torch.as_tensor(pool[:, None], dtype=torch.double, device=device),
                max_batch_size=2048,
                unique=True,
            )
        return chosen.flatten().int().cpu().tolist()

    return propose


def build_greedy_policy(task: CHAMOTask, seed: int, folder: Path):
    from unittest.mock import patch
    import gpytorch
    from scipy.spatial.distance import cdist
    from scipy.stats import rankdata
    import torch

    from synbo.algorithm.geometry import LibraryGeometry
    from synbo.algorithm.outcome import standardize_outcomes
    from synbo.algorithm.sg_model import GPSurrogateModel

    blocks = [np.ascontiguousarray(b, dtype=float) for b in task.blocks]
    geometry = LibraryGeometry.from_codes(blocks, task.codes)

    def propose(ids: list[int]) -> list[int]:
        pool = np.setdiff1d(np.arange(task.n), ids)
        x = np.column_stack([b[task.codes[ids, k]] for k, b in enumerate(blocks)])
        y_scaled = standardize_outcomes(task.y[ids])
        utilities = []
        with patch("synbo.algorithm.sg_model.fit_gpytorch_mll", _safe_fit_mll):
            for j in range(2):
                y = torch.as_tensor(y_scaled[:, j : j + 1], dtype=torch.double)
                fit = GPSurrogateModel(num_dims=x.shape[1], device="cpu")
                fit._geometry = geometry
                fit.fit(torch.as_tensor(x, dtype=torch.double), y)
                with torch.no_grad():
                    model = fit.model
                    ker = model.covar_module.base_kernel
                    scales = np.split(ker.lengthscale.numpy().ravel(), np.cumsum([b.shape[1] for b in blocks])[:-1])
                    tables = [cdist(b / s, b / s, "sqeuclidean") for b, s in zip(blocks, scales)]

                    def cross(rows):
                        dist = sum(tab[task.codes[rows, k, None], task.codes[ids, k][None, :]] for k, tab in enumerate(tables))
                        r = np.sqrt(5.0 * dist)
                        return model.covar_module.outputscale.item() * (1.0 + r + 5.0 * dist / 3.0) * np.exp(-r)

                    gram = cross(ids)
                    gram.flat[:: len(ids) + 1] += model.likelihood.noise.item()
                    constant = model.mean_module.constant.item()
                    try:
                        alpha = np.linalg.solve(gram, model.train_targets.numpy() - constant)
                        mu = cross(pool) @ alpha + constant
                        mu = mu * model.outcome_transform.stdvs.item() + model.outcome_transform.means.item()
                    except np.linalg.LinAlgError:
                        with gpytorch.settings.skip_posterior_variances():
                            x_pool = np.column_stack([b[task.codes[pool, k]] for k, b in enumerate(blocks)])
                            mu = model.posterior(torch.as_tensor(x_pool, dtype=torch.double)).mean.numpy().ravel()
                utilities.append(rankdata(-mu if j == 1 else mu))
        return pool[np.argsort(-np.mean(utilities, axis=0), kind="stable")[:BATCH_SIZE]].tolist()

    return propose


def build_cpu_policy(task: CHAMOTask, method: str, seed: int):
    sys.path.insert(0, str(LIB_DIR))
    if method == "random":
        return lambda ids: np.random.choice(np.setdiff1d(np.arange(task.n), ids), BATCH_SIZE, replace=False).tolist()
    if method == "ofat":
        sys.path.insert(0, str(LIB_DIR / "reference"))
        from batched_ofat import BatchedOFAT

        policy = None

        def propose(ids: list[int]) -> list[int]:
            nonlocal policy
            values = {i: float(task.score[i]) for i in ids}
            if policy is None:
                policy = BatchedOFAT(task.codes.tolist(), seed, ids, task.score[ids])
            else:
                policy.tell(values)
            return list(map(int, policy.ask(BATCH_SIZE, values)))

        return propose
    if method == "dragonfly":
        from dragon import make_dragon

        return make_dragon(task, seed)
    if method == "gryffin":
        from cpu import gryffin_policy

        return gryffin_policy(task, seed)
    raise ValueError(f"Unsupported CPU method: {method}")


# ---------------------------------------------------------------------------
# Worker execution
# ---------------------------------------------------------------------------

_TASK = None
_DEV = None
_METHOD = None


def _init_worker(method: str, gpu_id: int | None):
    global _TASK, _DEV, _METHOD
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    _METHOD = method
    _TASK = CHAMOTask(onehot=(method in ("synbo_oh", "std_oh")))
    if gpu_id is not None:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(gpu_id)
        _DEV = torch.device("cuda", gpu_id)
    else:
        if method in ("greedy", "gryffin"):
            try:
                import torch

                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
            except ImportError:
                pass
        _DEV = None


def _run_seed(seed: int) -> dict:
    method = _METHOD
    task = _TASK
    out_path = RUNS_DIR / method / f"{seed:03d}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    t0 = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)

    ids = list(task.meta["starts"][seed - 1])
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        if method in ("synbo", "std", "synbo_oh", "std_oh"):
            step_fn = build_synbo_policy(task, method, seed, folder, _DEV)
        elif method == "edbo":
            step_fn = build_edbo_policy(task, seed, _DEV)
        elif method == "bodi":
            step_fn = build_bodi_policy(task, seed, _DEV)
        elif method == "greedy":
            step_fn = build_greedy_policy(task, seed, folder)
        else:
            step_fn = build_cpu_policy(task, method, seed)

        log_path = folder / "native.log"
        with log_path.open("w") as sink, redirect_stdout(sink):
            while len(ids) < BUDGET:
                batch = [int(x) for x in step_fn(ids)]
                if len(batch) != BATCH_SIZE or len(set(ids + batch)) != len(ids) + BATCH_SIZE:
                    raise ValueError(f"Invalid batch {batch} for {method} seed {seed}")
                if min(batch) < 0 or max(batch) >= task.n:
                    raise ValueError(f"Out-of-range batch {batch} for {method} seed {seed}")
                ids.extend(batch)

    rec = dict(
        dataset="CHA_MO",
        method=method,
        seed=seed,
        rows=ids,
        seconds=round(time.monotonic() - t0, 2),
    )
    write_json(out_path, rec)
    return rec


def run_method(method: str, seeds: list[int], workers_per_gpu: int = 8, cpu_workers: int = 16) -> None:
    prepare_inputs()
    gpu_methods = {"synbo", "std", "synbo_oh", "std_oh", "edbo", "bodi"}
    todo = [s for s in seeds if not (RUNS_DIR / method / f"{s:03d}.json").exists()]
    if not todo:
        print(f"[{method:10s}] all {len(seeds)} seeds already complete.", flush=True)
        return

    t0 = time.monotonic()
    if method in gpu_methods:
        import torch

        n_gpus = torch.cuda.device_count()
        assert n_gpus >= 1, "CUDA GPUs required for GPU methods"
        pools = [
            ProcessPoolExecutor(
                workers_per_gpu,
                mp_context=mp.get_context("fork"),
                initializer=_init_worker,
                initargs=(method, g),
            )
            for g in range(n_gpus)
        ]
        try:
            futs = [pools[i % n_gpus].submit(_run_seed, s) for i, s in enumerate(todo)]
            recs = [f.result() for f in futs]
        finally:
            for p in pools:
                p.shutdown()
    else:
        n_w = min(cpu_workers, len(todo))
        with ProcessPoolExecutor(
            n_w, mp_context=mp.get_context("fork"), initializer=_init_worker, initargs=(method, None)
        ) as pool:
            recs = list(pool.map(_run_seed, todo))

    dt = time.monotonic() - t0
    print(f"[{method:10s}] finished {len(recs)} seeds in {dt:.1f}s (avg {dt/max(1,len(recs)):.2f}s/seed wall)", flush=True)


def launch_all(seeds: list[int]) -> None:
    prepare_inputs()
    logs_dir = OUT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    # Compile Gryffin C kernel library for fast exact categorical density
    density = logs_dir / "categorical_density.so"
    if not density.exists():
        subprocess.run(
            [
                "cc", "-std=c99", "-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared",
                str(LIB_DIR / "reference/categorical_density.c"), "-o", str(density),
            ],
            check=True,
        )

    # 1. Start CPU external env jobs (dragonfly, gryffin) + CPU native jobs (greedy, ofat, random) in background
    envs_root = Path.home() / "miniconda3/envs"
    seed_args = ["--seeds"] + [str(s) for s in seeds]
    bg_procs = []
    cpu_specs = [
        ("dragonfly", str(envs_root / "synbo-dragonfly/bin/python"), 20, {}),
        ("gryffin", str(envs_root / "gryffin_env/bin/python"), 24, {"GRYFFIN_KERNEL_LIBRARY": str(density)}),
        ("greedy", sys.executable, 20, {}),
        ("ofat", sys.executable, 4, {}),
        ("random", sys.executable, 4, {}),
    ]
    for method, py, w, extra_env in cpu_specs:
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            PYTHONNOUSERSITE="1",
            **extra_env,
        )
        log_fh = (logs_dir / f"{method}.log").open("wb")
        proc = subprocess.Popen(
            [py, "-u", __file__, "--method", method, "--cpu-workers", str(w), *seed_args],
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        bg_procs.append((method, proc, log_fh))
        print(f"Launched CPU method {method} (pid={proc.pid}, workers={w})", flush=True)

    # 2. Run GPU methods sequentially across all 4 GPUs (maximizing GPU utilization without OOM)
    for method, wpg in [("synbo", 6), ("std", 6), ("synbo_oh", 6), ("std_oh", 6), ("bodi", 6), ("edbo", 6)]:
        run_method(method, seeds, workers_per_gpu=wpg)

    # 3. Wait for all background CPU methods
    failures = []
    for method, proc, log_fh in bg_procs:
        rc = proc.wait()
        log_fh.close()
        if rc != 0:
            failures.append((method, rc))
        else:
            print(f"CPU method {method} exited cleanly (0)", flush=True)
    if failures:
        raise RuntimeError(f"Failed CPU methods: {failures}")
    print("\nALL 11 CHA-MO METHODS COMPLETE!", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*ALL_METHODS, "all", "prepare"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--cpu-workers", type=int, default=16)
    args = parser.parse_args()
    seeds = args.seeds or list(range(1, 101))
    if args.method == "prepare":
        prepare_inputs()
        print("Prepared CHA_MO inputs.", flush=True)
    elif args.method == "all":
        launch_all(seeds)
    else:
        run_method(args.method, seeds, workers_per_gpu=args.workers_per_gpu, cpu_workers=args.cpu_workers)


if __name__ == "__main__":
    main()
