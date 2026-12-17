"""Paired Suzuki and CHA controls for representation, order weights and lengthscales."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from botorch.models.model import Model
from gpytorch.constraints import GreaterThan, LessThan
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.priors import GammaPrior, NormalPrior
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as original
from synbo.algorithm.hc_kernel import HCKernel
from synbo.algorithm.sg_model import HCGPSurrogateModel

bench = original.bench
ARCHIVED = ("full", "fixed_order_mass", "fixed_lengthscales")
NEW = ("flat_chem", "flat_onehot", "hc_onehot", "free_mass", "bounded_mass", "block_scale")
BUDGET = 100
OUT = HERE / "results"
TASKS = {}
# Each linear combination is evaluated on the same seed before averaging.
CONTRASTS = {
    "flat_minus_hc_chem": {"flat_chem": 1, "full": -1},
    "flat_minus_hc_onehot": {"flat_onehot": 1, "hc_onehot": -1},
    "onehot_minus_chem_hc": {"hc_onehot": 1, "full": -1},
    "onehot_minus_chem_flat": {"flat_onehot": 1, "flat_chem": -1},
    "kernel_by_representation": {"flat_chem": 1, "full": -1, "flat_onehot": -1, "hc_onehot": 1},
    "fixed_mass_minus_native": {"fixed_order_mass": 1, "full": -1},
    "free_mass_minus_native": {"free_mass": 1, "full": -1},
    "free_mass_minus_bounded": {"free_mass": 1, "bounded_mass": -1},
    "block_scale_minus_ard": {"block_scale": 1, "full": -1},
    "fixed_scale_minus_block": {"fixed_lengthscales": 1, "block_scale": -1},
    "fixed_scale_minus_ard": {"fixed_lengthscales": 1, "full": -1},
}


def prepare(case):
    chemical, info, files = original.prepare(case)
    tables = []
    for factor, block in zip(info["factors"], chemical["arrays"], strict=True):
        if case == "CHA" and factor in {"temperature", "concentration"}:
            tables.append(block)
            continue
        identity = np.eye(len(block))
        tables.append(identity)
    TASKS[case] = {"chem": chemical, "onehot": {**chemical, "arrays": tables}}
    info["onehot_dimensions"] = [table.shape[1] for table in tables]
    return info, files


class LogRatioKernel(HCKernel):
    """An explicit log ratio with optional hard upper bound in the MAP optimizer."""
    def __init__(self, dims, bounded, block_scales):
        super().__init__(dims, max_order=2, _block_scales=block_scales)
        # Equal MAP objective, parameterization and initial point for both controls.
        constraint = LessThan(0., transform=None) if bounded else GreaterThan(-float("inf"), transform=None)
        self.register_constraint("raw_order_decay", constraint)
        self.register_prior("order_decay_logit_prior", NormalPrior(-1., 0.75),
                            lambda m: m.raw_order_decay,
                            lambda m, v: m.initialize(raw_order_decay=v.clamp(max=0.) if bounded else v))
        self.initialize(raw_order_decay=-1.)

    @property
    def order_masses(self):
        second = self.raw_order_decay[0].sigmoid()
        return torch.stack((1 - second, second))


class FlatPosterior(bench.FiniteHCKernelPosterior):
    """Evaluate a single joint Matérn using cached squared distances per factor."""
    def __init__(self, model, codes, levels, selected, device):
        Model.__init__(self)
        self.codes = torch.as_tensor(codes, device=device, dtype=torch.long)
        self.outputscale = model.covar_module.outputscale.to(device)
        scales = model.covar_module.base_kernel.lengthscale.flatten().split([a.shape[1] for a in levels])
        self.tables = []
        for block, scale in zip(levels, scales, strict=True):
            values = torch.as_tensor(block, dtype=torch.double, device=device) / scale
            self.tables.append(torch.cdist(values, values, compute_mode="donot_use_mm_for_euclid_dist").square())
        self._condition_on_observations(model, selected, device)

    def cov(self, left, right):
        squared = sum(t[left[..., i], right[..., i]] for i, t in enumerate(self.tables))
        radius = (5 * squared).sqrt()
        return self.outputscale * (1 + radius + (5 / 3) * squared) * (-radius).exp()


def variant(arm, audit):
    class StudyModel(HCGPSurrogateModel):
        def _build_covar_module(self):
            if arm.startswith("flat_"):
                # Match the initialization and Gamma prior per coordinate in the native HCKernel.
                scales = torch.cat([torch.full((dim,), scale) for dim, scale in
                                    zip(self.descriptor_dims, self._geometry.blocks, strict=True)])
                kernel = MaternKernel(nu=2.5, ard_num_dims=self.num_dims,
                                      lengthscale_prior=GammaPrior(torch.full_like(scales, 3.), 3. / scales))
                kernel.lengthscale = scales
            elif arm in {"free_mass", "bounded_mass"}:
                kernel = LogRatioKernel(self.descriptor_dims, arm == "bounded_mass", self._geometry.blocks)
            else:
                cov = super()._build_covar_module()
                if arm == "block_scale":
                    for i, old in enumerate(cov.base_kernel.component_kernels):
                        initial = old.lengthscale.flatten()[0].detach()
                        component = MaternKernel(nu=2.5, active_dims=old.active_dims,
                                                 lengthscale_prior=old.lengthscale_prior)
                        component.lengthscale = initial
                        cov.base_kernel.component_kernels[i] = component
                return cov
            cov = ScaleKernel(kernel, outputscale_prior=GammaPrior(5., 0.5))
            cov.outputscale = 1.
            return cov

        def fit(self, train_x, train_y):
            super().fit(train_x, train_y)
            kernel = self.model.covar_module.base_kernel
            mass = np.nan
            if isinstance(kernel, HCKernel):
                mass = kernel.order_masses[1].item()
                if not 0 < mass < 1 or (arm == "bounded_mass" and mass > 0.5):
                    raise ValueError(f"Bad second-order mass for {arm}: {mass}")
            n_scales = sum(p.numel() for n, p in kernel.named_parameters() if n.endswith("raw_lengthscale") and p.requires_grad)
            expected = len(self.descriptor_dims) if arm == "block_scale" else self.num_dims
            if n_scales != expected:
                raise ValueError(f"Expected {expected} learned scales, found {n_scales}")
            audit.append(mass)
    return StudyModel


def campaign(job):
    case, seed, arm = job
    task = TASKS[case]["onehot" if arm.endswith("onehot") else "chem"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    q = original.Q
    ids = task["starts"][seed].copy()
    y = task["outcomes"][:, 0]
    audit = []
    with ExitStack() as stack:
        folder = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(bench, "HCGPSurrogateModel", variant(arm, audit)))
        if arm.startswith("flat_"):
            stack.enter_context(patch.object(bench, "FiniteHCKernelPosterior", FlatPosterior))
        while len(ids) < BUDGET and not (y[ids[-q:]] >= task["threshold"]).any():
            torch.manual_seed(seed)
            batch = bench.propose_single(task, ids, q, seed, 2, folder, torch.device("cpu"))
            if len(batch) != q or len(set(ids + batch)) != len(ids) + q:
                raise ValueError(f"Invalid batch in {job}")
            ids.extend(batch)
        retries = folder / "fit_retries.txt"
        retry_count = len(retries.read_text().splitlines()) if retries.exists() else 0
    if len(audit) != len(ids) // q - 1:
        raise ValueError(f"Incomplete fit audit for {job}")
    return pd.DataFrame(dict(dataset=case, seed=seed, arm=arm, batch=np.arange(len(ids)) // q,
                             position=np.arange(1, len(ids) + 1), candidate_id=task["candidate_ids"][ids],
                             yield_pct=y[ids], order2_mass=np.repeat([np.nan] + audit, q))), retry_count


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    archived_dir = HERE.parent / "results"
    archive = json.loads((archived_dir / "protocol.json").read_text())
    for f, expected in archive["sha256"].items():
        if digest(original.ROOT / f) != expected:
            raise ValueError(f"Archived input or model has changed: {f}")
    info = {case: prepare(case)[0] for case in original.CASES}
    for case, values in info.items():
        for name, value in archive["datasets"][case].items():
            if values[name] != value:
                raise ValueError(f"Changed archived protocol field: {case} {name}")
    old_file = archived_dir / "target_trajectories.csv"
    old = pd.read_csv(old_file, float_precision="round_trip")
    old = old[old.arm.isin(ARCHIVED) & (old.position <= BUDGET)]
    jobs = [(case, s, arm) for s in original.SEEDS for case in original.CASES for arm in NEW]
    workers = int(os.environ.get("SYNBO_STUDY_WORKERS", min(24, len(os.sched_getaffinity(0)))))
    protocol = dict(datasets=info, seeds=list(original.SEEDS), budget=BUDGET, q=original.Q, init="design A, two candidates",
                    stopping="use entire first qualifying batch including initial batch, censor at 100",
                    acquisition=archive["acquisition"], device=archive["device"], archived=list(ARCHIVED), new=list(NEW),
                    contrasts=CONTRASTS, inference="20000 paired percentile bootstrap resamples, seed 20261123; exact two-sided Pratt signed rank, one Holm family across all 22 tests",
                    packages={p:version(p) for p in archive["packages"]}, python=sys.version.split()[0],
                    source_sha256={**archive["sha256"], **{str(p.relative_to(original.ROOT)): digest(p) for p in (
                        old_file, archived_dir / "protocol.json", Path(__file__), original.EXP / "utils/significance.py")}},
                    workers=workers)
    bench.write_json(OUT / "protocol.json", protocol)
    frames = [old]
    retries = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = {pool.submit(campaign, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                frame, retry = future.result()
            except Exception as e:
                raise RuntimeError(f"Failed campaign {futures[future]}") from e
            retries += retry
            frames.append(frame)
            if i % 25 == 0:
                print(f"Completed {i}/{len(jobs)} new campaigns", flush=True)
    trace = pd.concat(frames, ignore_index=True).sort_values(["dataset", "seed", "arm", "position"])
    path = OUT / "trajectories.csv.gz"
    tmp = path.with_suffix(".tmp")
    trace.to_csv(tmp, index=False, compression={"method":"gzip", "mtime":0})
    tmp.replace(path)
    protocol.update(new_campaigns=len(jobs), archived_campaigns=old.groupby(["dataset","arm","seed"]).ngroups,
                    extended_fit_retries=retries, trace_sha256=digest(path))
    bench.write_json(OUT / "protocol.json", protocol)
    print(f"Saved {len(trace)} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
