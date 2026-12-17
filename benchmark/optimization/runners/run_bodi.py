"""Run the current paired attainment designs with the repository's BODi policy."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
import traceback
import warnings

from botorch.acquisition import qLogExpectedImprovement
from botorch.exceptions.warnings import InputDataWarning
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf_discrete
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior
import numpy as np
import pandas as pd
import torch


RESULTS = Path(__file__).resolve().parents[1] / "comparison_results"
HTE = RESULTS / "cross_dataset_HTE/top05_bh_suzuki_cha_100rounds_tabpfn_v2_bo_aligned_20261119_01"
IR = RESULTS / "Iridium_dehalo/iridium_mordred_top01_tabpfn_v2_bo_20261119_01"
OUTPUT = RESULTS / "bodi_attainment_20261120"
ORIGIN_SNAPSHOT = OUTPUT / "source_snapshot/run_bodi.py"
METHOD = "BODi"
POLICY_REVISION = "dac36d424954fe2900ac2358d91342fd9213fd32"
DICTIONARY_SIZE = 128
SOBOL_SAMPLES = 128
ACQUISITION_CHUNK = 1024


@dataclass(frozen=True)
class Task:
    dataset: str
    target: str
    factors: tuple[str, ...]
    levels: tuple[tuple, ...]
    threshold: float
    quantile: float
    starts: dict
    protocols: dict
    budget: int
    ids: np.ndarray
    outcomes: np.ndarray
    codes: torch.Tensor


def load_tasks():
    tasks, hashes = {}, {}
    seeds = list(range(1, 101))
    for archive, hash_key in ((HTE, "reference_file_sha256"), (IR, "reference_sha256")):
        reference = archive / "reference"
        registry = json.loads((archive / "provenance.json").read_text())[hash_key]
        config = json.loads((reference / "config.json").read_text())
        quantile = config["target_quantile"]
        if archive == HTE:
            specs = config["tasks"]
            protocols = {name: (p["initial"], p["batch"]) for name, p in config["protocols"].items()}
            assert quantile == 0.995 and protocols == {"A": (2, 2), "B": (5, 5)}
        else:
            specs = {"IR": {"factors": ["CN", "NN"], "target": "rate_constant", "candidates": 1152,
                            "threshold": config["threshold"], "target_candidates": config["qualifying_candidates"]}}
            protocols = {"A": (config["initial_n"], config["batch_size"])}
            assert quantile == 0.999 and protocols == {"A": (2, 2)}
        assert config["budget"] == 100 and config["seeds"] == seeds
        inputs = ["config.json"]
        for task, spec in specs.items():
            folder = reference / "inputs" / task
            path = folder / "candidates.csv"
            frame = pd.read_csv(path, float_precision="round_trip")
            ids = frame["candidate_id"].to_numpy(dtype=int)
            outcomes = frame[spec["target"]].to_numpy(np.float64)
            factors = tuple(spec["factors"])
            categories = [pd.factorize(frame[column]) for column in factors]
            codes = np.column_stack([encoded for encoded, _ in categories])
            threshold = spec["threshold"]
            assert len(frame) == spec["candidates"] and frame["candidate_id"].is_unique, task
            assert (codes >= 0).all() and len(np.unique(codes, axis=0)) == len(codes), task
            assert np.isfinite(outcomes).all() and np.quantile(outcomes, quantile) == threshold, task
            assert np.count_nonzero(outcomes >= threshold) == spec["target_candidates"], task
            starts_file = folder / "initial_ids.json"
            starts = json.loads(starts_file.read_text())
            assert set(starts) == {str(seed) for seed in seeds}, task
            positions = {candidate: i for i, candidate in enumerate(ids)}
            for seed in seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(frame)) if archive == HTE else rng.choice(len(frame), 2, replace=False)
                for protocol, (size, _) in protocols.items():
                    assert starts[str(seed)][protocol] == ids[order[:size]].tolist(), (task, protocol, seed)
            tasks[task] = Task(
                "B-H" if task.startswith("BH") else "Ir-Br" if task == "IR" else task,
                spec["target"], factors, tuple(tuple(levels.tolist()) for _, levels in categories),
                threshold, quantile,
                {int(seed): {p: [positions[c] for c in points] for p, points in start.items()}
                 for seed, start in starts.items()},
                protocols, config["budget"], ids, outcomes, torch.as_tensor(codes, dtype=torch.double),
            )
            inputs.extend([str(path.relative_to(reference)), str(starts_file.relative_to(reference))])
        hashes[str(reference.relative_to(RESULTS))] = {}
        for relative in inputs:
            digest = hashlib.sha256((reference / relative).read_bytes()).hexdigest()
            assert digest == registry[relative], relative
            hashes[str(reference.relative_to(RESULTS))][relative] = digest
    return tasks, seeds, hashes


def sample_dictionary(category_counts, seed):
    """Draw the diverse random dictionary in frozen category order."""
    rng = np.random.default_rng(seed)
    maximum = max(category_counts)
    dictionary = np.empty((DICTIONARY_SIZE, len(category_counts)), dtype=np.int64)
    for row in dictionary:
        theta = np.diff(np.r_[0.0, np.sort(rng.uniform(size=maximum - 1)), 1.0])
        for dim, count in enumerate(category_counts):
            probabilities = theta
            if count != maximum:
                probabilities = rng.choice(theta, size=count, replace=False)
                probabilities = probabilities / probabilities.sum()
            row[dim] = rng.choice(count, p=probabilities)
    return dictionary


def dictionary_embedding(codes, category_counts, seed):
    """Embed candidate conditions by normalized Hamming distance."""
    dictionary = sample_dictionary(category_counts, seed)
    return (codes[:, None, :] != torch.from_numpy(dictionary)[None, :, :]).to(codes.dtype).mean(dim=-1)


def fit_model(train_x, train_y):
    standard_y = (train_y - train_y.mean()) / train_y.std(unbiased=False).clamp_min(1e-8)
    kernel = MaternKernel(nu=2.5, ard_num_dims=DICTIONARY_SIZE, lengthscale_prior=GammaPrior(3.0, 0.6))
    kernel.lengthscale = 5.0
    likelihood = GaussianLikelihood(noise_prior=GammaPrior(2.0, 100.0), noise_constraint=GreaterThan(1e-6))
    likelihood.initialize(noise=0.01)
    model = SingleTaskGP(
        train_X=train_x, train_Y=standard_y[:, None], likelihood=likelihood.to(train_x),
        covar_module=ScaleKernel(kernel, outputscale_prior=GammaPrior(5.0, 0.5)),
        mean_module=ConstantMean(), outcome_transform=None,
    ).to(train_x)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model.eval(), standard_y.max()


def propose(model, best_f, choices, size, seed):
    acquisition = qLogExpectedImprovement(
        model, best_f=best_f,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([SOBOL_SAMPLES]), seed=seed),
    )
    candidates, values = optimize_acqf_discrete(
        acquisition, q=size, choices=choices, max_batch_size=ACQUISITION_CHUNK, unique=True,
    )
    # Distinct candidate rows may share a dictionary embedding.
    matched = []
    available = torch.ones(len(choices), dtype=torch.bool)
    for candidate in candidates:
        matches = (choices == candidate).all(dim=1) & available
        local = int(matches.nonzero()[0].item())
        matched.append(local)
        available[local] = False
    if len(matched) != size or not torch.isfinite(values).all():
        raise RuntimeError("BODi failed to select a full batch with finite acquisition scores")
    return matched, values.tolist()


def run_campaign(task, protocol, seed, *, embedding=dictionary_embedding, method=METHOD):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    _, size = task.protocols[protocol]
    selected = task.starts[seed][protocol].copy()
    scores = [None] * len(selected)
    category_counts = tuple(map(len, task.levels))
    outcomes = torch.from_numpy(task.outcomes)
    remaining = np.ones(len(task.ids), dtype=bool)
    remaining[selected] = False
    while len(selected) < task.budget and task.outcomes[selected].max() < task.threshold:
        step_seed = seed * 10_000 + len(selected) // size
        x = embedding(task.codes, category_counts, step_seed)
        model, best_f = fit_model(x[selected], outcomes[selected])
        pool = np.flatnonzero(remaining)
        batch, values = propose(model, best_f, x[pool], size, step_seed)
        positions = pool[batch]
        selected.extend(positions.tolist())
        scores.extend(values)
        remaining[positions] = False
    outcome = task.outcomes[selected]
    hits = np.flatnonzero(outcome >= task.threshold)
    success = bool(hits.size)
    batch = np.arange(len(selected)) // size
    trace = pd.DataFrame(dict(
        experiment=np.arange(1, len(selected) + 1), candidate_id=task.ids[selected],
        batch=batch, batch_end=(batch + 1) * size, outcome=outcome,
        best_so_far=np.maximum.accumulate(outcome), acquisition=np.where(batch == 0, "initial", "qLogEI"),
        acquisition_score=scores, dictionary_seed=pd.array(
            [seed * 10_000 + int(i) if i else None for i in batch], dtype="Int64"
        ),
    ))
    return trace, dict(
        method=method, seed=seed, protocol=protocol, threshold=task.threshold, batch_size=size,
        initial_ids=trace.candidate_id.iloc[:size].tolist(), first_hit_position=int(hits[0]) + 1 if success else None,
        status="success" if success else "budget_exhausted", success=success,
        experiments=len(selected), restricted_cost=len(selected),
    )


def campaign_folder(protocol, task, seed):
    return OUTPUT / "runs" / protocol / task / f"seed_{seed:02d}"


def init_worker(tasks):
    global WORKER_TASKS
    WORKER_TASKS = tasks
    warnings.filterwarnings("ignore", message="Data (input features|outcome observations).*", category=InputDataWarning)


def run_one(protocol, task, seed):
    folder = campaign_folder(protocol, task, seed)
    start = time.perf_counter()
    trace, result = run_campaign(WORKER_TASKS[task], protocol, seed)
    result.update(task=task, selection_seconds=time.perf_counter() - start)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        trace.to_csv(staged / "trajectory.csv", index=False)
        (staged / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        staged.rename(folder)
    return result["experiments"], result["selection_seconds"]


def main():
    tasks, seeds, hashes = load_tasks()
    jobs = [(protocol, task, seed) for seed in seeds for task, data in tasks.items() for protocol in data.protocols]
    manifest = dict(
        method=METHOD, historical_policy_revision=POLICY_REVISION,
        code_sha256=hashlib.sha256(ORIGIN_SNAPSHOT.read_bytes()).hexdigest(),
        dictionary_size=DICTIONARY_SIZE, sobol_samples=SOBOL_SAMPLES, acquisition_chunk=ACQUISITION_CHUNK,
        device="cpu", torch_threads_per_worker=1, seeds=seeds, planned_campaigns=len(jobs),
        dictionary_seed="10000 * seed + batch_index (initial batch index is 0)", reference_sha256=hashes,
        policy="Categorical factor levels in frozen table order, per-batch diverse random dictionary, "
               "normalized Hamming embedding, fresh Matern 5/2 ARD GP, sequential finite-table qLogEI.",
        tasks={name: dict(dataset=task.dataset, target=task.target, factors=task.factors, levels=task.levels,
                          quantile=task.quantile, threshold=task.threshold, budget=task.budget,
                          protocols=task.protocols) for name, task in tasks.items()},
        versions={name: version(name) for name in ("torch", "botorch", "gpytorch", "numpy", "pandas", "scipy")},
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_file = OUTPUT / "provenance.json"
        contents = json.dumps(manifest, indent=2) + "\n"
        if manifest_file.exists() and manifest_file.read_text() != contents:
            raise ValueError("Existing BODi output was produced with a different configuration or runner")
        manifest_file.write_text(contents)
        pending = [job for job in jobs if not (campaign_folder(*job) / "result.json").is_file()]
        workers = int(os.environ.get("BODI_WORKERS", min(48, len(os.sched_getaffinity(0)))))
        print(f"BODi: {len(pending)} pending of {len(jobs)} campaigns, {workers} workers", flush=True)
        if not pending:
            return
        torch.set_num_threads(1)
        failed = []
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=(tasks,)) as pool:
            futures = {pool.submit(run_one, *job): job for job in pending}
            for count, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                try:
                    experiments, seconds = future.result()
                except Exception:
                    failed.append(job)
                    print(f"Failed {job}", flush=True)
                    traceback.print_exc()
                    continue
                if count <= 12 or count % 25 == 0 or count == len(pending):
                    print(f"{count}/{len(pending)} {job} {experiments} experiments, {seconds:.1f}s", flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} failed campaigns: {failed}")


if __name__ == "__main__":
    main()
