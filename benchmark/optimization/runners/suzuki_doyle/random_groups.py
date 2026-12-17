"""Suzuki chemical-block ablation. Run from the project venv with single-threaded BLAS."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
import json
from math import comb, sqrt
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from botorch.models.model import Model
from gpytorch.kernels import MaternKernel
from gpytorch.priors import GammaPrior
from synbo.algorithm.geometry import LibraryGeometry

from common import DATA, Design, EXP, OUT, destination

sys.path.insert(0, str(EXP / "runners"))
from run_order3_ablation import (
    CROSS_REF, FiniteHCKernelPosterior, HCGPSurrogateModel, propose_single,
)

RESULT = OUT.parent / "suzuki_random_chemical_groups"
DESCRIPTORS = ("Doyle", "RDKit")
PARTITIONS = (701, 702, 703, 704, 705)
ARCHIVE = CROSS_REF / "reference/inputs/Suzuki"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class MatchedPriorGP(HCGPSurrogateModel):
    """Keep the original lengthscale prior and initialization attached to each feature."""
    def __init__(self, *, permutation, **settings):
        super().__init__(**settings)
        self.permutation = permutation

    def _build_covar_module(self):
        cov = super()._build_covar_module()
        blocks = cov.base_kernel.component_kernels
        init = torch.cat([b.lengthscale.detach().flatten() for b in blocks])[self.permutation]
        rates = torch.cat([b.lengthscale_prior.rate.expand(b.ard_num_dims) for b in blocks])[self.permutation]
        for j, (native, lengths, rate) in enumerate(zip(
            list(blocks), init.split(self.descriptor_dims), rates.split(self.descriptor_dims)
        )):
            if (rate == native.lengthscale_prior.rate).all() and (lengths == native.lengthscale).all():
                continue
            mixed = MaternKernel(nu=native.nu, active_dims=native.active_dims,
                                 ard_num_dims=native.ard_num_dims,
                                 lengthscale_prior=GammaPrior(torch.full_like(rate, 3.), rate))
            mixed.lengthscale = lengths
            blocks[j] = mixed
        return cov


class MixedPosterior(FiniteHCKernelPosterior):
    """Exact block Matérn from per-reagent contributions to squared ARD distances."""
    def __init__(self, model, codes, arrays, selected, device, *, grouping):
        Model.__init__(self)
        kernel = model.covar_module.base_kernel
        self.codes = grouping.factor_codes
        self.tables = []
        length = torch.cat([c.lengthscale.flatten() for c in kernel.component_kernels])
        weights = torch.zeros((len(length), len(arrays)), dtype=length.dtype)
        weights[grouping.permutation, grouping.new_block] = length.reciprocal().square()
        for squared, local_weights in zip(grouping.squared_distances, weights.split(grouping.dims)):
            self.tables.append(squared @ local_weights)
        self.coefficients = model.covar_module.outputscale * kernel.order_masses
        self._condition_on_observations(model, selected, device)

    def cov(self, left, right):
        distance2 = self.tables[0][left[..., 0], right[..., 0]]
        for factor, table in enumerate(self.tables[1:], start=1):
            distance2 = distance2 + table[left[..., factor], right[..., factor]]
        r = distance2.clamp_min(0.).sqrt() * sqrt(5.)
        k = (1. + r + r.square() / 3.) * torch.exp(-r)
        sums = k.sum(dim=-1)
        pairs = (sums.square() - k.square().sum(dim=-1)) * 0.5
        d = len(self.tables)
        return self.coefficients[0] / d * sums + self.coefficients[1] / comb(d, 2) * pairs


class Grouping:
    def __init__(self, arrays, codes, outcomes, permutation):
        self.dims = [a.shape[1] for a in arrays]
        self.permutation = torch.as_tensor(permutation, dtype=torch.long)
        self.new_block = torch.repeat_interleave(torch.arange(len(arrays)), torch.tensor(self.dims))
        self.factor_codes = torch.as_tensor(codes, dtype=torch.long)
        self.squared_distances = [torch.as_tensor((a[:, None] - a[None, :]) ** 2) for a in arrays]
        x = np.column_stack([a[codes[:, j]] for j, a in enumerate(arrays)])
        reordered = np.ascontiguousarray(x[:, permutation])
        np.testing.assert_array_equal(reordered[:, np.argsort(permutation)], x)
        mixed = np.split(reordered, np.cumsum(self.dims)[:-1], axis=1)
        rows = np.arange(len(codes))[:, None]
        self.task = dict(prior_geometry=LibraryGeometry.from_codes(arrays, codes), arrays=mixed, codes=np.broadcast_to(rows, codes.shape), outcomes=outcomes[:, None],
                         surrogate_factory=partial(MatchedPriorGP, permutation=self.permutation),
                         posterior_factory=partial(MixedPosterior, grouping=self))


def inputs():
    d = Design()
    base = pd.read_csv(ARCHIVE / "candidates.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(d.frame.rename(columns={"index":"candidate_id"})[base.columns], base)
    assert json.loads((ARCHIVE / "initial_ids.json").read_text()) == d.meta["starts"]
    assert json.loads((CROSS_REF / "reference/config.json").read_text())["tasks"]["Suzuki"]["threshold"] == d.meta["threshold"]
    assert len(d.ids) == 4608 and (d.y >= d.meta["threshold"]).sum() == 24
    missing = d.frame.missing_data.eq("yes")
    assert missing.sum() == 13 and (d.y[missing] == 0).all()
    assert digest(OUT / "inputs/candidates.csv") == d.meta["candidate_hash"]
    for filename, expected in d.meta["source_descriptor_hashes"].items():
        assert digest(DATA / "descriptors" / filename) == expected
    feature_file = ARCHIVE / "synbo_features.npz"
    feature_hash = digest(feature_file)
    provenance = json.loads((CROSS_REF / "provenance.json").read_text())
    assert feature_hash == provenance["frozen_features"]["Suzuki"]["sha256"]
    with np.load(feature_file) as frozen:
        blocks = np.split(frozen["x"], np.cumsum(frozen["dims"])[:-1], axis=1)
    rdkit = []
    for j, b in enumerate(blocks):
        code = d.codes[:, j]
        _, first = np.unique(code, return_index=True)
        levels = b[first].copy()
        np.testing.assert_array_equal(levels[code], b)
        rdkit.append(levels)
    inputs = {name: [StandardScaler().fit_transform(a) for a in arrays]
              for name, arrays in (("Doyle", d.arrays), ("RDKit", rdkit))}
    return d, inputs, feature_hash


def setup():
    global design, groups, raw_arrays
    torch.set_num_threads(1)
    design, raw_arrays, rdkit_hash = inputs()
    meta = dict(
        seeds=[1,100], partitions=PARTITIONS, protocols=design.meta["protocols"], budget=100,
        candidates=len(design.ids), threshold=design.meta["threshold"], missing_as_zero=13,
        candidate_sha256=design.meta["candidate_hash"], start_file_sha256=digest(ARCHIVE / "initial_ids.json"),
        doyle_sha256=design.meta["source_descriptor_hashes"], rdkit_sha256=rdkit_hash,
        dtype="CPU float64", source_factors=design.factors, batch_counts_include_initial=True,
        feature_priors="ARD prior and initial lengthscale travel with each original column",
        contrast="(shuffled - chemical on RDKit) minus (shuffled - chemical on Doyle)",
        partitions_by_descriptor={},
    )
    groups = {}
    for desc, arrays in raw_arrays.items():
        dims = [a.shape[1] for a in arrays]
        origins = np.repeat(np.arange(len(dims)), dims)
        partitions = {}
        for seed in PARTITIONS:
            perm = np.random.default_rng(seed).permutation(len(origins))
            counts = [np.bincount(part, minlength=len(dims)).tolist()
                      for part in np.split(origins[perm], np.cumsum(dims)[:-1])]
            assert all(np.count_nonzero(row) >= 2 for row in counts)
            partitions[seed] = dict(permutation=perm.tolist(), source_counts_by_block=counts)
            groups[desc, seed] = Grouping(arrays, design.codes, design.y, perm)
        meta["partitions_by_descriptor"][desc] = dict(widths=dims, layouts=partitions)
    design.results = RESULT
    path = RESULT / "design.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(meta, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == serialized
    else:
        path.write_text(serialized)


def slug(descriptor, layout):
    return f"{descriptor.lower()}_{layout}"


def campaign(group, protocol, seed):
    selected = design.starts(protocol, seed)
    q = design.meta["protocols"][protocol]
    with TemporaryDirectory(prefix="suzuki-group-") as temp:
        while len(selected) < 100 and design.y[selected].max() < design.meta["threshold"]:
            torch.manual_seed(seed)
            chosen = propose_single(group.task, selected, q, seed, 2, Path(temp), torch.device("cpu"))
            assert len(chosen) == q and len(set(selected + chosen)) == len(selected) + q
            selected.extend(chosen)
    return selected


def run_job(job):
    desc, partition, protocol, seed = job
    method = slug(desc, partition)
    started = time.monotonic()
    selected = campaign(groups[desc, partition], protocol, seed)
    design.save(method, protocol, seed, selected, time.monotonic()-started)
    return job


def identity_replay():
    """Verify the original per-column settings and complete unshuffled controls."""
    checks = []
    for desc, arrays in raw_arrays.items():
        dims = [a.shape[1] for a in arrays]
        settings = dict(device=torch.device("cpu"), num_dims=sum(dims), descriptor_dims=dims, max_order=2)
        geometry = LibraryGeometry.from_codes(arrays, design.codes)
        reference_model = HCGPSurrogateModel(**settings)
        reference_model._geometry = geometry
        reference = reference_model._build_covar_module().base_kernel
        for partition in PARTITIONS:
            group = groups[desc, partition]
            mixed_model = group.task["surrogate_factory"](**settings)
            mixed_model._geometry = geometry
            mixed = mixed_model._build_covar_module().base_kernel
            for attr in ("initial_length", "concentration", "rate"):
                original = prior_vector(reference, attr)[group.permutation]
                torch.testing.assert_close(original, prior_vector(mixed, attr), rtol=0, atol=0)
            torch.testing.assert_close(reference.order_masses, mixed.order_masses, rtol=0, atol=0)
        natural = Grouping(arrays, design.codes, design.y, np.arange(sum(dims)))
        for protocol in design.meta["protocols"]:
            seed = 5
            task = dict(arrays=arrays, codes=design.codes, outcomes=design.y[:, None])
            expected = design.starts(protocol, seed)
            q = design.meta["protocols"][protocol]
            with TemporaryDirectory() as directory:
                while len(expected) < 100 and design.y[expected].max() < design.meta["threshold"]:
                    torch.manual_seed(seed)
                    expected.extend(propose_single(task, expected, q, seed, 2, Path(directory), torch.device("cpu")))
            actual = campaign(natural, protocol, seed)
            assert actual == expected, (desc, protocol, seed, actual, expected)
            checks.append(dict(descriptor=desc, protocol=protocol, seed=seed, candidate_count=len(actual),
                               matched_native_ids=design.ids[actual].tolist()))
    (RESULT / "validation.json").write_text(json.dumps(dict(
        per_feature_init_and_gamma_parameters_exact=True,
        verified_partitions=list(PARTITIONS), identity_replays=checks,
    ), indent=2) + "\n")


def prior_vector(kernel, attribute):
    values = []
    for block in kernel.component_kernels:
        if attribute == "initial_length":
            values.append(block.lengthscale.detach().flatten())
        else:
            values.append(getattr(block.lengthscale_prior, attribute).expand(block.ard_num_dims))
    return torch.cat(values)


def main():
    setup()
    complete = 0
    jobs = [(desc, layout, protocol, seed) for seed in range(1,101)
            for layout in PARTITIONS for protocol in ("A","B") for desc in DESCRIPTORS
            if not destination(slug(desc, layout), protocol, seed, RESULT).exists()]
    workers = min(int(os.environ.get("SUZUKI_GROUP_WORKERS","56")), len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(run_job, job):job for job in jobs}
        failed = []
        for future in as_completed(futures):
            try:
                future.result()
                complete += 1
                if complete % 50 == 0:
                    print("Completed", complete, "of", len(jobs), flush=True)
            except Exception as exc:
                failed.append(futures[future])
                print("Failed", futures[future], repr(exc), flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} incomplete trajectories")


if __name__ == "__main__":
    main()
