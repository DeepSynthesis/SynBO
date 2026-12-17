"""Paired ablation comparing HCGP inter_order=2 vs inter_order=3 across all current benchmark cases.

Cases covered (matching publication_tables/table1_performance.csv):
  - B-H (BH1..BH5, d=4): Protocol A (init=2, q=2, budget=100) & Protocol B (init=5, q=5, budget=100)
  - Suzuki (d=5):        Protocol A & Protocol B
  - CHA (d=5):           Protocol A & Protocol B
  - TrpB (d=4):          Protocol B (init=5, q=5, budget=100)
  - dye_lasers (d=3):    Protocol B (init=5, q=5, budget=100, original thresholds & top 0.5% score)
Note: Ir-Br has d=2 descriptor blocks, so inter_order=3 is mathematically identical to inter_order=2
(min(3, 2) == 2).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from math import comb
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
import tempfile
import traceback
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch

from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator

from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.acq_function import EHVIAcquisitionFunction, EIAcquisitionFunction
from synbo.algorithm.bo_core import BayesianOptimizer
from synbo.algorithm.sg_model import HCGPSurrogateModel

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO_ROOT = BASE.parents[1]
INPUTS_ROOT = BASE / "inputs"
CROSS_REF = INPUTS_ROOT / "hte"
IR_REF = INPUTS_ROOT / "ir_br"
BH_DESC_DIR = BASE.parent / "datasets/B-H_HTE/descriptors"
OUT_ROOT = BASE / "results/order3_ablation"

sys.path.insert(0, str(HERE / "library_comparison"))
sys.path.insert(0, str(BASE / "utils"))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, suffix=".tmp") as handle:
        tmp = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class FiniteHCKernelPosterior(Model):
    """Exact factor-table cached posterior for HCKernel of any max_order R."""

    @property
    def num_outputs(self):
        return 1

    @property
    def batch_shape(self):
        return torch.Size()

    def __init__(self, model, codes, levels, selected, device):
        super().__init__()
        kernel = model.covar_module.base_kernel
        self.max_order = int(kernel.max_order)
        self.codes = torch.as_tensor(codes, device=device, dtype=torch.long)
        self.tables = []
        for table, component in zip(levels, kernel.component_kernels):
            local = torch.as_tensor(table, dtype=torch.double)
            self.tables.append(component.forward(local, local).to_dense().to(device))
        self.coefficients = (model.covar_module.outputscale * kernel.order_masses).to(device)
        self._condition_on_observations(model, selected, device)

    def _condition_on_observations(self, model, selected, device):
        train = self.codes[selected]
        prior = self.cov(train[:, None, :], train[None, :, :])
        noise = model.likelihood.noise.item()
        chol = torch.linalg.cholesky(prior + torch.eye(len(train), dtype=torch.double, device=device) * noise)
        constant = model.mean_module.constant.item()
        targets = model.train_targets.to(device)
        weights = torch.cholesky_solve((targets - constant)[:, None], chol).squeeze(-1)
        self.marginals = torch.empty(len(self.codes), dtype=torch.double, device=device)
        self.solved = torch.empty((len(self.codes), len(selected)), dtype=torch.double, device=device)
        self.scale = model.outcome_transform.stdvs.item()
        shift = model.outcome_transform.means.item()
        for begin in range(0, len(self.codes), 4096):
            sl = slice(begin, begin + 4096)
            cross = self.cov(self.codes[sl, None, :], train[None, :, :])
            self.marginals[sl] = (cross @ weights + constant) * self.scale + shift
            self.solved[sl] = torch.linalg.solve_triangular(chol, cross.T, upper=False).T

    def cov(self, left, right):
        max_r = self.max_order
        elementary = None
        for used, table in enumerate(self.tables, start=1):
            k = table[left[..., used - 1], right[..., used - 1]]
            if elementary is None:
                elementary = [torch.ones_like(k)] + [torch.zeros_like(k) for _ in range(max_r)]
            for order in range(min(used, max_r), 0, -1):
                elementary[order] = elementary[order] + elementary[order - 1] * k
        d = len(self.tables)
        total = None
        for order in range(1, max_r + 1):
            term = (self.coefficients[order - 1] / comb(d, order)) * elementary[order]
            total = term if total is None else total + term
        return total

    def posterior(self, X, **kwargs):
        ids = X[..., 0].long()
        codes = self.codes[ids]
        factors = self.solved[ids]
        covariance = self.cov(codes.unsqueeze(-2), codes.unsqueeze(-3)) - factors @ factors.transpose(-2, -1)
        distribution = MultivariateNormal(self.marginals[ids], DenseLinearOperator(covariance * self.scale**2))
        return GPyTorchPosterior(distribution)


def assemble_descriptors(task: dict, rows) -> np.ndarray:
    return np.column_stack([arr[task["codes"][rows, j]] for j, arr in enumerate(task["arrays"])])


def validate_posterior(native, cached, task, available, seed, device):
    rng = np.random.default_rng(seed)
    n_check = min(5, len(available))
    ids = rng.choice(available, size=(min(4, max(1, len(available) // n_check)), n_check), replace=False)
    x = assemble_descriptors(task, ids.ravel()).reshape(ids.shape[0], ids.shape[1], -1)
    p = native.posterior(torch.as_tensor(x, dtype=torch.double))
    q = cached.posterior(torch.as_tensor(ids[..., None], device=device, dtype=torch.double))
    torch.testing.assert_close(q.mean.cpu(), p.mean, atol=5e-7, rtol=5e-6)
    torch.testing.assert_close(q.mvn.covariance_matrix.cpu(), p.mvn.covariance_matrix, atol=5e-7, rtol=5e-6)


@contextmanager
def native_fit_retries(folder: Path, count: int):
    def fit(mll):
        try:
            return fit_gpytorch_mll(mll)
        except ModelFittingError:
            with (folder / "fit_retries.txt").open("a") as log:
                log.write(f"{count} observations: retrying fit_gpytorch_mll with max_attempts=30\n")
            return fit_gpytorch_mll(mll, max_attempts=30)

    with patch("synbo.algorithm.sg_model.fit_gpytorch_mll", fit):
        yield


@contextmanager
def bounded_fused_ehvi():
    from fused_logehvi import evaluate as fused_evaluate

    native_choice = EHVIAcquisitionFunction.optimize_acqf_discrete
    native_areas = qLogExpectedHypervolumeImprovement._compute_log_qehvi

    def bounded(acquisition, q, choices, max_batch_size, **kwargs):
        cells = acquisition.acquisition_function.cell_lower_bounds.shape[-2]
        budget = int(os.environ.get("SYNBO_EHVI_CELL_BUDGET", "24000"))
        chunk = max(1, min(max_batch_size, budget // max(1, cells)))
        return native_choice(acquisition, q, choices, max_batch_size=chunk, **kwargs)

    def checked_areas(acquisition, samples, X=None):
        value = fused_evaluate(acquisition, samples, X)
        q = samples.shape[-2]
        if not hasattr(acquisition, "checked_q"):
            acquisition.checked_q = set()
        if q not in acquisition.checked_q:
            reference = native_areas(acquisition, samples[:, :1], X=X[:1] if X is not None else None)
            torch.testing.assert_close(value[:1], reference, rtol=1e-8, atol=1e-9)
            acquisition.checked_q.add(q)
        return value

    with patch.object(EHVIAcquisitionFunction, "optimize_acqf_discrete", bounded), patch.object(
        qLogExpectedHypervolumeImprovement, "_compute_log_qehvi", checked_areas
    ):
        yield


def extract_factor_blocks_from_matrix(cand: pd.DataFrame, factors: list[str], x_all: np.ndarray, dims: list[int]):
    arrays = []
    codes = []
    start = 0
    for f, d in zip(factors, dims):
        block = x_all[:, start : start + d]
        vals = cand[f].astype(str)
        levels = sorted(vals.unique().tolist())
        cat = pd.Categorical(vals, categories=levels)
        c = cat.codes.astype(np.int64)
        table = np.empty((len(levels), d), dtype=np.float64)
        for idx in range(len(levels)):
            rows = np.flatnonzero(c == idx)
            table[idx] = block[rows[0]]
            # Verify every row with this level has identical block features
            assert np.allclose(block[rows], table[idx], atol=1e-12, rtol=1e-12), f"Non-factor block {f}"
        arrays.append(np.ascontiguousarray(table))
        codes.append(c)
        start += d
    return arrays, np.stack(codes, axis=1)


def library_input_directory(case):
    directories = {"TrpB": "trpb", "dye_lasers": "dye_lasers"}
    return INPUTS_ROOT / directories[case]


@lru_cache(maxsize=None)
def check_descriptor_files(dataset):
    lock = json.loads((HERE / "locked_descriptors.json").read_text())
    for relative, expected in lock[dataset].items():
        filename = BASE.parent / relative
        if hashlib.sha256(filename.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Locked descriptor input differs: {filename}")


def load_task(case_name: str) -> dict:
    check_descriptor_files("B-H" if case_name.startswith("BH") else case_name)
    if case_name in ("BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA"):
        ref = CROSS_REF
        cfg = json.loads((ref / "config.json").read_text())
        tcfg = cfg["tasks"][case_name]
        cand = pd.read_csv(ref / case_name / "candidates.csv")
        init_ids = json.loads((ref / case_name / "initial_ids.json").read_text())
        y_all = cand[tcfg["target"]].to_numpy(dtype=np.float64)[:, None]
        thr = float(tcfg["threshold"])
        factors = tcfg["factors"]
        npz_path = ref / case_name / "synbo_features.npz"
        if case_name == "CHA":
            z = np.load(npz_path)
            x_all = z["x"].astype(np.float64)
            dims = z["dims"].tolist()
            arrays, codes = extract_factor_blocks_from_matrix(cand, factors, x_all, dims)
        else:
            arrays = []
            codes = []
            for f in factors:
                folder = BASE.parent / "datasets" / tcfg["dataset"] / "descriptors"
                df = pd.read_csv(folder / f"{f}_dft.csv", index_col=0, float_precision="round_trip")
                df.index = df.index.astype(str)
                vals = cand[f].astype(str)
                levels = sorted(vals.unique().tolist())
                raw = df.loc[levels].to_numpy(dtype=np.float64)
                scaled = StandardScaler().fit_transform(raw)
                arrays.append(np.ascontiguousarray(scaled))
                codes.append(pd.Categorical(vals, categories=levels).codes.astype(np.int64))
            codes = np.stack(codes, axis=1)
        return dict(
            name=case_name,
            kind="single",
            arrays=arrays,
            codes=codes,
            outcomes=y_all,
            hit_mask=(y_all[:, 0] >= thr),
            starts=init_ids,
            threshold=thr,
            budget=100,
        )
    elif case_name == "Ir-Br":
        cfg = json.loads((IR_REF / "config.json").read_text())
        cand = pd.read_csv(IR_REF / "candidates.csv")
        init_ids = json.loads((IR_REF / "initial_ids.json").read_text())
        y_all = cand["rate_constant"].to_numpy(dtype=np.float64)[:, None]
        thr = float(cfg["threshold"])
        z = np.load(IR_REF / "synbo_features.npz")
        x_all = z["x"].astype(np.float64)
        dims = z["dims"].tolist()
        arrays, codes = extract_factor_blocks_from_matrix(cand, ["CN", "NN"], x_all, dims)
        arrays = [StandardScaler().fit_transform(a) for a in arrays]
        return dict(
            name="Ir-Br",
            kind="single",
            arrays=arrays,
            codes=codes,
            outcomes=y_all,
            hit_mask=(y_all[:, 0] >= thr),
            starts=init_ids,
            threshold=thr,
            budget=100,
        )
    elif case_name in {"TrpB", "dye_lasers"}:
        # Both protocols share candidate row IDs. Rebuild batch-five starts from
        # their published seed when only the frozen batch-two archive is present.
        p = library_input_directory(case_name)
        meta = json.loads((p / "design.json").read_text())
        with np.load(p / "inputs.npz", allow_pickle=False) as z:
            codes = z["codes"].astype(np.int64)
            score = z["score"].astype(np.float64)
            outcomes = z["outcomes"].astype(np.float64)
            arrays = [np.ascontiguousarray(z[f"block{i}"].astype(np.float64)) for i in range(codes.shape[1])]
        starts = {}
        for seed, frozen in enumerate(meta["starts"], 1):
            sample = np.random.default_rng(seed).permutation(len(codes))[:5].tolist()
            if sample[:len(frozen)] != frozen:
                raise ValueError(f"Unexpected frozen start for {case_name}, seed {seed}")
            starts[str(seed)] = {"A": sample[:2], "B": sample}
        if case_name == "TrpB":
            thr = float(meta["threshold"])
            return dict(name=case_name, kind="single",
                        arrays=[StandardScaler().fit_transform(a) for a in arrays],
                        codes=codes, outcomes=outcomes, hit_mask=score >= thr,
                        starts=starts, threshold=thr, budget=100)
        peak, overlap, rate = outcomes.T
        orig_mask = (peak > 0.67) & (overlap < 0.20) & (rate > 0.16)
        top005_mask = score >= float(np.quantile(score, .995))
        return dict(
            name="dye_lasers",
            kind="dye",
            arrays=arrays,
            codes=codes,
            outcomes=outcomes,
            hit_mask=orig_mask,
            top005_mask=top005_mask,
            starts=starts,
            budget=100,
        )
    else:
        raise ValueError(f"Unknown case: {case_name}")


def propose_single(task: dict, selected: list[int], q: int, seed: int, order: int, folder: Path, device: torch.device) -> list[int]:
    dims = [a.shape[1] for a in task["arrays"]]
    engine = BayesianOptimizer(
        random_seed=seed,
        sg_model="HCGP",
        acq_func="EI",
        device=torch.device("cpu"),
        inter_order=order,
        progress_level=0,
        save_dir=folder,
    )
    surrogate_type = task.get("surrogate_factory", HCGPSurrogateModel)
    surrogate = surrogate_type(device=torch.device("cpu"), num_dims=sum(dims), descriptor_dims=dims, max_order=order)
    surrogate._geometry = task.get("prior_geometry") or LibraryGeometry.from_codes(task["arrays"], task["codes"])
    previous = engine._load_warmup()
    if previous:
        surrogate.set_init_hparam(previous[0])
    x = torch.as_tensor(assemble_descriptors(task, selected), dtype=torch.double)
    y = torch.as_tensor(standardize_outcomes(task["outcomes"][selected]), dtype=torch.double)
    with native_fit_retries(folder, len(selected)):
        surrogate.fit(x, y)
    remain = remaining_candidates(len(task["codes"]), selected, seed)
    with torch.no_grad():
        posterior_type = task.get("posterior_factory", FiniteHCKernelPosterior)
        cache = posterior_type(surrogate.model, task["codes"], task["arrays"], selected, device)
        validate_posterior(surrogate.model, cache, task, remain, seed + len(selected), device)
        sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed)
        acquisition = EIAcquisitionFunction(cache, sampler, y.to(device), device)
        best, _ = acquisition.optimize_acqf_discrete(
            q,
            torch.as_tensor(remain[:, None], device=device, dtype=torch.double),
            max_batch_size=2048,
        )
    engine._save_warmup([surrogate.hparam_state_dict()])
    return best.flatten().long().cpu().tolist()


def propose_dye(task: dict, selected: list[int], q: int, seed: int, order: int, folder: Path, device: torch.device, *, sg_model="HCGP") -> list[int]:
    dims = [a.shape[1] for a in task["arrays"]]
    x_all = assemble_descriptors(task, np.arange(len(task["codes"])))
    remain = remaining_candidates(len(x_all), selected, seed)
    y = standardize_outcomes(task["outcomes"][selected]) * np.array([1.0, -1.0, 1.0])
    settings = [
        dict(opt_direct=d, metric_weight=1.0, opt_range=r)
        for d, r in zip(["max", "min", "max"], [[0, 1], [0, 1], [-0.01, 2.0]])
    ]
    bo = BayesianOptimizer(
        random_seed=seed,
        device=device,
        sg_model=sg_model,
        acq_func="EHVI",
        accuracy="tiny",
        inter_order=order,
        progress_level=0,
        save_dir=folder,
    )
    bo._geometry = task.get("prior_geometry") or LibraryGeometry.from_codes(task["arrays"], task["codes"])
    from finite_std_attainment import bounded_ehvi
    bounded = bounded_fused_ehvi if device.type == "cuda" else bounded_ehvi
    with bounded(), native_fit_retries(folder, len(selected)):
        best, *_ = bo.optimize(x_all[selected], y, x_all[remain], settings, q, dims)
    byrow = {row.tobytes(): int(i) for i, row in zip(remain, x_all[remain])}
    return [byrow[row.tobytes()] for row in best]


_WORKER_TASK = None
_WORKER_DEVICE = None


def _init_worker(case_name: str, gpu_id: int):
    global _WORKER_TASK, _WORKER_DEVICE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER_DEVICE = torch.device("cuda", gpu_id)
    torch.cuda.set_device(_WORKER_DEVICE)
    _WORKER_TASK = load_task(case_name)
    warnings.filterwarnings("ignore", message=r"Data \(outcome observations\) is not standardized.*")


def _run_campaign(args):
    proto, order, seed = args
    task = _WORKER_TASK
    device = _WORKER_DEVICE
    case_name = task["name"]
    q = 2 if proto == "A" else 5
    budget = task["budget"]
    folder = OUT_ROOT / f"order_{order}" / case_name / proto / f"seed_{seed:03d}"
    result_path = folder / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    # Remove stale warm-start if restarting an incomplete seed
    warm_file = folder / "hcgp_warm_start.pt"
    if warm_file.exists():
        warm_file.unlink()

    t0 = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    ids = list(task["starts"][str(seed)][proto])
    assert len(ids) == q and len(set(ids)) == q
    hit_mask = task["hit_mask"]

    while True:
        hits = np.flatnonzero(hit_mask[ids])
        if hits.size or len(ids) >= budget:
            break
        torch.manual_seed(seed)
        if task["kind"] == "dye":
            batch = propose_dye(task, ids, q, seed, order, folder, device)
        else:
            batch = propose_single(task, ids, q, seed, order, folder, device)
        assert len(batch) == q and len(set(ids + batch)) == len(ids) + q
        ids.extend(batch)

    hits = np.flatnonzero(hit_mask[ids])
    first_hit = int(hits[0] + 1) if hits.size else None
    out = dict(
        case=case_name,
        protocol=proto,
        order=order,
        seed=seed,
        success=bool(hits.size),
        experiments=len(ids),
        first_hit_position=first_hit,
        seconds=round(time.monotonic() - t0, 3),
    )
    if task["kind"] == "dye":
        top_hits = np.flatnonzero(task["top005_mask"][ids])
        out["top005_success"] = bool(top_hits.size)
        out["top005_experiments"] = int(((top_hits[0] // q) + 1) * q) if top_hits.size else budget
    # Clean up warm start after completion to save disk space
    if warm_file.exists():
        warm_file.unlink()
    write_json(folder / "trajectory.json", ids)
    write_json(result_path, out)
    return out


ALL_SPECS = [
    ("BH1", "A"), ("BH2", "A"), ("BH3", "A"), ("BH4", "A"), ("BH5", "A"),
    ("BH1", "B"), ("BH2", "B"), ("BH3", "B"), ("BH4", "B"), ("BH5", "B"),
    ("Suzuki", "A"), ("Suzuki", "B"),
    ("CHA", "A"), ("CHA", "B"),
    ("Ir-Br", "A"),
    ("TrpB", "B"),
    ("dye_lasers", "B"),
]


def run_ablation(cases: list[str], orders: list[int], seeds: list[int], gpus: list[int], workers_per_gpu: int):
    specs = [sp for sp in ALL_SPECS if sp[0] in cases]
    # Group by case_name so each worker pool loads the task once
    by_case: dict[str, list[str]] = {}
    for c, p in specs:
        by_case.setdefault(c, []).append(p)

    t_all = time.monotonic()
    for case_name, protos in by_case.items():
        jobs = []
        for order in orders:
            for proto in protos:
                for seed in seeds:
                    rpath = OUT_ROOT / f"order_{order}" / case_name / proto / f"seed_{seed:03d}" / "result.json"
                    if not rpath.exists():
                        jobs.append((proto, order, seed))
        if not jobs:
            print(f"[{case_name}] already complete ({len(protos)*len(orders)*len(seeds)} runs)", flush=True)
            continue
        t_case = time.monotonic()
        wpg = min(4, workers_per_gpu) if case_name in ("TrpB", "dye_lasers") else workers_per_gpu
        print(f"[{case_name}] launching {len(jobs)} jobs across GPUs {gpus} ({wpg} workers/GPU)...", flush=True)
        pools = [
            ProcessPoolExecutor(
                max_workers=wpg,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(case_name, g),
            )
            for g in gpus
        ]
        done = 0
        try:
            futures = [pools[i % len(pools)].submit(_run_campaign, job) for i, job in enumerate(jobs)]
            for f in as_completed(futures):
                res = f.result()
                done += 1
                if done % max(1, len(jobs) // 5) == 0 or done == len(jobs):
                    print(
                        f"  [{case_name}] {done}/{len(jobs)} ({time.monotonic()-t_case:.1f}s) "
                        f"last=order{res['order']}/{res['protocol']}/s{res['seed']}:{res['experiments']}({'hit' if res['success'] else 'cap'})",
                        flush=True,
                    )
        finally:
            for pool in pools:
                pool.shutdown()
        print(f"[{case_name}] finished {len(jobs)} jobs in {time.monotonic()-t_case:.1f}s", flush=True)
    print(f"Total elapsed: {time.monotonic()-t_all:.1f}s", flush=True)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def exact_mcnemar_p(s2: np.ndarray, s3: np.ndarray) -> float:
    b = int(np.sum(s2 & (~s3)))
    c = int(np.sum((~s2) & s3))
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def summarize(seeds: list[int], compare_order: int = 3):
    from significance import signed_rank_exact, stars

    rows = []
    for order in (1, 2, 3):
        for case_name, proto in ALL_SPECS:
            for seed in seeds:
                p = OUT_ROOT / f"order_{order}" / case_name / proto / f"seed_{seed:03d}" / "result.json"
                if p.exists():
                    rows.append(json.loads(p.read_text()))
    df = pd.DataFrame(rows)
    if df.empty:
        print("No results found.")
        return
    df.to_csv(OUT_ROOT / "all_campaigns.csv", index=False)

    t1 = pd.read_csv(BASE / "comparison_results/publication_tables/table1_performance.csv")
    t1_synbo = t1[t1["method"] == "SynBO"].set_index(["dataset", "protocol"])

    groups = [
        ("B-H", "A", ["BH1", "BH2", "BH3", "BH4", "BH5"]),
        ("B-H", "B", ["BH1", "BH2", "BH3", "BH4", "BH5"]),
        ("Suzuki", "A", ["Suzuki"]),
        ("Suzuki", "B", ["Suzuki"]),
        ("CHA", "A", ["CHA"]),
        ("CHA", "B", ["CHA"]),
        ("Ir-Br", "A", ["Ir-Br"]),
        ("TrpB", "B", ["TrpB"]),
        ("dye_lasers", "B", ["dye_lasers"]),
    ]

    summary_rows = []
    for ds_label, proto, members in groups:
        sub = df[(df["case"].isin(members)) & (df["protocol"] == proto)]
        s2 = sub[sub["order"] == 2]
        sc = sub[sub["order"] == compare_order]
        if s2.empty or sc.empty:
            continue
        m2 = s2.groupby("seed").agg(exp_sum=("experiments", "sum"), exp_mean=("experiments", "mean"), hit_sum=("success", "sum"), n=("success", "count"))
        mc = sc.groupby("seed").agg(exp_sum=("experiments", "sum"), exp_mean=("experiments", "mean"), hit_sum=("success", "sum"), n=("success", "count"))
        m2 = m2[m2["n"] == len(members)]
        mc = mc[mc["n"] == len(members)]
        common = m2.index.intersection(mc.index)
        if len(common) == 0:
            continue
        m2 = m2.loc[common]
        mc = mc.loc[common]

        diff_per_seed = (mc["exp_mean"] - m2["exp_mean"]).to_numpy()
        diff_int = (mc["exp_sum"] - m2["exp_sum"]).to_numpy()
        ci_lo, ci_hi = bootstrap_ci(diff_per_seed)
        sr = signed_rank_exact(diff_int)
        p2 = s2.set_index(["case", "seed"]).sort_index()
        pc = sc.set_index(["case", "seed"]).sort_index()
        common_pairs = p2.index.intersection(pc.index)
        p_mcnemar = exact_mcnemar_p(p2.loc[common_pairs, "success"].to_numpy(bool), pc.loc[common_pairs, "success"].to_numpy(bool))

        mean2 = float(m2["exp_mean"].mean())
        meanc = float(mc["exp_mean"].mean())
        delta = meanc - mean2
        pct = 100.0 * delta / mean2
        hit2 = 100.0 * float(p2.loc[common_pairs, "success"].mean())
        hitc = 100.0 * float(pc.loc[common_pairs, "success"].mean())
        t1_mean = float(t1_synbo.loc[(ds_label, proto), "mean_capped_experiments"])
        t1_hit = float(t1_synbo.loc[(ds_label, proto), "hit_percent"])

        summary_rows.append(
            dict(
                dataset=ds_label,
                protocol=proto,
                campaigns=len(common_pairs),
                t1_order2_mean=round(t1_mean, 2),
                order2_mean=round(mean2, 2),
                **{f"order{compare_order}_mean": round(meanc, 2)},
                **{f"delta_o{compare_order}_minus_o2": round(delta, 2)},
                pct_change=round(pct, 2),
                ci95_low=round(ci_lo, 2),
                ci95_high=round(ci_hi, 2),
                order2_hit_pct=round(hit2, 1),
                **{f"order{compare_order}_hit_pct": round(hitc, 1)},
                wilcoxon_p=sr["p_raw"],
                sig=stars(sr["p_raw"]),
                mcnemar_p=p_mcnemar,
                order2_median_sec=round(float(p2.loc[common_pairs, "seconds"].median()), 2),
                **{f"order{compare_order}_median_sec": round(float(pc.loc[common_pairs, "seconds"].median()), 2)},
            )
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(OUT_ROOT / f"summary_order{compare_order}_vs_order2.csv", index=False)
    print(f"\n=== Order {compare_order} vs Order 2 Paired Ablation Summary ===")
    print(out_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"])
    parser.add_argument("--orders", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--compare-order", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--gpus", type=str, default="0,1,2,3")
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    seeds = list(range(1, args.seeds + 1))
    if not args.summarize_only:
        gpus = [int(x) for x in args.gpus.split(",")]
        run_ablation(args.cases, args.orders, seeds, gpus, args.workers_per_gpu)
    summarize(seeds, compare_order=args.compare_order)


if __name__ == "__main__":
    main()
