"""Unified locked-protocol (d_rms + Yeo-Johnson) ablation runner.

Runs P0, P1, and P2 ablation phases with per-seed atomic JSON checkpointing
under benchmark/ablation/runs/.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import warnings

import numpy as np
import torch
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel
from gpytorch.priors import GammaPrior, NormalPrior
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/ablation/protocol/protocol_a"))
sys.path.insert(0, str(REPO / "benchmark/optimization/runners"))
sys.path.insert(0, str(REPO / "benchmark/optimization"))

import distance_calibrated as proto
import locked_benchmark as lb
import run_order3_ablation as bench
from finite_std_attainment import propose as propose_std
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.hc_kernel import HCKernel
from synbo.algorithm.sg_model import HCGPSurrogateModel
import synbo.algorithm.bo_core as bo_core

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"


def linear_zscore_outcomes(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    out = np.empty_like(arr, dtype=np.float64)
    for j in range(arr.shape[1]):
        col = arr[:, j : j + 1]
        if len(col) < 2 or float(np.std(col)) == 0.0:
            out[:, j] = 0.0
        else:
            out[:, j] = StandardScaler().fit_transform(col).ravel()
    return out


class FreeOrderHCKernel(HCKernel):
    """Order-2 HCKernel with unconstrained log-ratio order weights (may exceed 0.5)."""

    def __init__(self, descriptor_dims, max_order=2, *, _block_scales=None):
        super().__init__(descriptor_dims, max_order=max_order, _block_scales=_block_scales)
        assert self.max_order == 2
        self.register_constraint("raw_order_decay", GreaterThan(-float("inf"), transform=None))
        self.register_prior(
            "order_decay_logit_prior",
            NormalPrior(-1.0, 0.75),
            lambda m: m.raw_order_decay,
            lambda m, v: m.initialize(raw_order_decay=v),
        )
        self.initialize(raw_order_decay=-1.0)

    @property
    def order_masses(self):
        second = self.raw_order_decay[0].sigmoid()
        return torch.stack((1.0 - second, second))


class EqualMassHCKernel(HCKernel):
    """Order-2 HCKernel with fixed equal weights (0.5, 0.5)."""

    def __init__(self, descriptor_dims, max_order=2, *, _block_scales=None):
        super().__init__(descriptor_dims, max_order=max_order, _block_scales=_block_scales)
        assert self.max_order == 2
        self.raw_order_decay.requires_grad_(False)

    @property
    def order_masses(self):
        return self.reference.new_full((2,), 0.5)


def make_variant_model(variant: str):
    if variant == "native":
        return HCGPSurrogateModel

    class VariantHCGP(HCGPSurrogateModel):
        def _build_covar_module(self):
            cov = super()._build_covar_module()
            if variant == "fixed_decay":
                cov.base_kernel.raw_order_decay.requires_grad_(False)
            elif variant == "equal_mass":
                scales = self._geometry.blocks if self._geometry is not None else None
                cov.base_kernel = EqualMassHCKernel(
                    descriptor_dims=self.descriptor_dims,
                    max_order=self.max_order,
                    _block_scales=scales,
                )
            elif variant == "free_mass":
                scales = self._geometry.blocks if self._geometry is not None else None
                cov.base_kernel = FreeOrderHCKernel(
                    descriptor_dims=self.descriptor_dims,
                    max_order=self.max_order,
                    _block_scales=scales,
                )
            elif variant == "fixed_drms":
                for comp in cov.base_kernel.component_kernels:
                    comp.raw_lengthscale.requires_grad_(False)
            elif variant == "block_iso":
                for i, old in enumerate(cov.base_kernel.component_kernels):
                    init_ls = float(old.lengthscale.flatten()[0].detach().item())
                    comp = MaternKernel(
                        nu=2.5,
                        active_dims=old.active_dims,
                        lengthscale_prior=GammaPrior(3.0, 3.0 / init_ls),
                    )
                    comp.lengthscale = init_ls
                    cov.base_kernel.component_kernels[i] = comp
            else:
                raise ValueError(f"Unknown variant: {variant}")
            return cov

        def fit(self, train_x, train_y):
            super().fit(train_x, train_y)
            k = self.model.covar_module.base_kernel
            if variant == "fixed_decay":
                assert not k.raw_order_decay.requires_grad
            elif variant == "equal_mass":
                assert isinstance(k, EqualMassHCKernel) and abs(float(k.order_masses[1]) - 0.5) < 1e-6
            elif variant == "free_mass":
                assert isinstance(k, FreeOrderHCKernel)
            elif variant == "fixed_drms":
                assert all(not c.raw_lengthscale.requires_grad for c in k.component_kernels)
            elif variant == "block_iso":
                assert all(c.raw_lengthscale.numel() == 1 for c in k.component_kernels)

    return VariantHCGP


def run_campaign(task, start, model_name, seed, device, *, order=2, variant="native", linear_y=False):
    rows = list(start)
    np.random.seed(seed)
    random.seed(seed)
    surrogate_cls = make_variant_model(variant)

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        # Patch standardize_outcomes if linear_y, and HCGPSurrogateModel for variant
        patches = []
        if linear_y:
            patches.append(patch.object(bench, "standardize_outcomes", linear_zscore_outcomes))
        if variant != "native":
            patches.append(patch.object(bench, "HCGPSurrogateModel", surrogate_cls))
            patches.append(patch.object(bo_core, "HCGPSurrogateModel", surrogate_cls))
        for p in patches:
            p.start()
        try:
            task_run = dict(task)
            if variant != "native":
                task_run["surrogate_factory"] = surrogate_cls
            while len(rows) < 100 and not task_run["hit_mask"][rows[-2:]].any():
                torch.manual_seed(seed)
                if task_run["kind"] == "dye":
                    gp = "HCGP" if model_name == "synbo" else "GP"
                    batch = bench.propose_dye(task_run, rows, 2, seed, order, folder, device, sg_model=gp)
                elif model_name == "synbo":
                    batch = bench.propose_single(task_run, rows, 2, seed, order, folder, device)
                else:
                    batch = propose_std(task_run, rows, seed, folder, device, batch_size=2)
                if len(batch) != 2 or len(set(rows + batch)) != len(rows) + 2:
                    raise ValueError(f"Invalid batch {batch} at seed {seed}")
                rows.extend(batch)
        finally:
            for p in reversed(patches):
                p.stop()
    return rows


_TASKS = {}
_DEV = None


def init_worker(gpu: int):
    global _DEV
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(gpu)
    _DEV = torch.device("cuda", gpu)
    warnings.filterwarnings("ignore", message=r"Data \(outcome observations\) is not standardized.*")


def run_one(job):
    cat, arm, case, model, seed, order, variant, linear_y, scale_mult = job
    path = RUNS_DIR / cat / arm / case / model / f"{seed:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    task, starts = _TASKS[case]
    if scale_mult != 1.0:
        g = task["prior_geometry"]
        scaled_g = LibraryGeometry(
            tuple(max(0.5, float(x * scale_mult)) for x in g.blocks),
            max(0.5, float(g.flat * scale_mult)),
        )
        task = dict(task, prior_geometry=scaled_g)
    t0 = time.monotonic()
    rows = run_campaign(
        task, starts[seed], model, seed, _DEV, order=order, variant=variant, linear_y=linear_y
    )
    cost, hit = lb.score(rows, starts[seed], task["hit_mask"])
    rec = dict(
        category=cat, arm=arm, case=case, model=model, seed=seed,
        order=order, variant=variant, linear_y=linear_y, scale=scale_mult,
        cost=cost, hit=hit, rows=rows, seconds=round(time.monotonic() - t0, 2),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.replace(path)
    return rec


def execute(specs, workers_per_gpu=7):
    for spec in specs:
        case = spec[2]
        if case not in _TASKS:
            _TASKS[case] = proto.load_case(case, "native")
    n_gpus = torch.cuda.device_count()
    pools = [
        ProcessPoolExecutor(workers_per_gpu, mp_context=mp.get_context("fork"), initializer=init_worker, initargs=(g,))
        for g in range(n_gpus)
    ]
    try:
        for cat, arm, case, model, nseeds, order, variant, linear_y, scale_mult in specs:
            t0 = time.monotonic()
            futs = [
                pools[(s - 1) % n_gpus].submit(
                    run_one, (cat, arm, case, model, s, order, variant, linear_y, scale_mult)
                )
                for s in range(1, nseeds + 1)
            ]
            recs = [f.result() for f in futs]
            c = np.array([r["cost"] for r in recs])
            h = np.array([r["hit"] for r in recs])
            print(
                f"[{cat}/{arm:12s}] {case:10s} {model:5s} (N={nseeds:3d}, {time.monotonic()-t0:6.1f}s): "
                f"mean={c.mean():5.2f}, med={np.median(c):4.1f}, hits={h.sum():3d}/{nseeds}",
                flush=True,
            )
    finally:
        for p in pools:
            p.shutdown()


SINGLE_CASES = [("BH1", 50), ("BH2", 50), ("BH3", 50), ("BH4", 50), ("BH5", 50),
                ("Suzuki", 100), ("CHA", 100), ("Ir-Br", 100), ("TrpB", 100)]


def build_specs(phase: str):
    specs = []
    if phase == "p0_linear_zscore":
        for case, n in [("BH1", 50), ("BH2", 50), ("BH3", 50), ("BH4", 50), ("BH5", 50),
                        ("Suzuki", 100), ("CHA", 100), ("Ir-Br", 100)]:
            specs.append(("output_transform", "linear_zscore", case, "synbo", n, 2, "native", True, 1.0))
    elif phase == "p0_order_single":
        for case, n in SINGLE_CASES:
            specs.append(("order", "order_1", case, "synbo", n, 1, "native", False, 1.0))
            if case != "Ir-Br":  # Ir-Br has d=2 factors, so order 3 == order 2
                specs.append(("order", "order_3", case, "synbo", n, 3, "native", False, 1.0))
    elif phase == "p1_weights_single":
        for arm in ("fixed_decay", "equal_mass", "free_mass"):
            for case, n in SINGLE_CASES:
                specs.append(("order_weights", arm, case, "synbo", n, 2, arm, False, 1.0))
    elif phase == "p1_granularity_single":
        for arm in ("fixed_drms", "block_iso"):
            for case, n in SINGLE_CASES:
                specs.append(("lengthscale_granularity", arm, case, "synbo", n, 2, arm, False, 1.0))
    elif phase == "dye_p0_order":
        specs.append(("order", "order_1", "dye_lasers", "synbo", 100, 1, "native", False, 1.0))
        specs.append(("order", "order_3", "dye_lasers", "synbo", 100, 3, "native", False, 1.0))
    elif phase == "dye_p1_weights":
        for arm in ("fixed_decay", "equal_mass", "free_mass"):
            specs.append(("order_weights", arm, "dye_lasers", "synbo", 100, 2, arm, False, 1.0))
    elif phase == "dye_p1_granularity":
        for arm in ("fixed_drms", "block_iso"):
            specs.append(("lengthscale_granularity", arm, "dye_lasers", "synbo", 100, 2, arm, False, 1.0))
    elif phase == "dye_p2_scales":
        for arm, mult in [("scale_0.5", 0.5), ("scale_2.0", 2.0)]:
            for m in ("synbo", "std"):
                specs.append(("scales", arm, "dye_lasers", m, 100, 2, "native", False, mult))
    else:
        raise ValueError(f"Unknown phase: {phase}")
    return specs


if __name__ == "__main__":
    phases = sys.argv[1:]
    for ph in phases:
        print(f"\n========== STARTING PHASE: {ph} ==========", flush=True)
        w = 6 if ph.startswith("dye_") else 8
        execute(build_specs(ph), workers_per_gpu=w)
    print("\nALL REQUESTED PHASES COMPLETE.", flush=True)
