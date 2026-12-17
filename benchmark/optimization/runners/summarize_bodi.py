"""Validate each BODi trajectory and compare with the current paired baselines."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from run_bodi import HTE, IR, METHOD, ORIGIN_SNAPSHOT, OUTPUT, campaign_folder, load_tasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from significance import holm, signed_rank_exact  # noqa: E402


def validate_campaign(name, task, protocol, seed, *, output=OUTPUT):
    folder = output / campaign_folder(protocol, name, seed).relative_to(OUTPUT)
    result = json.loads((folder / "result.json").read_text())
    trace = pd.read_csv(folder / "trajectory.csv", float_precision="round_trip")
    ids = trace.candidate_id.to_numpy(dtype=int)
    outcome = trace.outcome.to_numpy(dtype=np.float64)
    _, size = task.protocols[protocol]
    start_ids = task.ids[task.starts[seed][protocol]].tolist()
    actual = pd.Series(task.outcomes, index=task.ids).loc[ids].to_numpy()
    count = len(trace)
    batch = np.arange(count) // size
    hits = np.flatnonzero(outcome >= task.threshold)
    first_hit = int(hits[0]) + 1 if hits.size else None
    success = first_hit is not None
    cost = (hits[0] // size + 1) * size if success else task.budget
    assert (result["task"], result["protocol"], result["seed"], result["method"]) == (name, protocol, seed, METHOD), folder
    assert result["threshold"] == task.threshold and result["batch_size"] == size, folder
    assert size <= count <= task.budget and count % size == 0 and trace.candidate_id.is_unique, folder
    assert ids[:size].tolist() == start_ids == result["initial_ids"], folder
    assert np.array_equal(outcome, actual), folder
    assert np.array_equal(trace.best_so_far, np.maximum.accumulate(actual)), folder
    assert np.array_equal(trace.experiment, np.arange(1, count + 1)), folder
    assert np.array_equal(trace.batch, batch) and np.array_equal(trace.batch_end, (batch + 1) * size), folder
    assert trace.acquisition.iloc[:size].eq("initial").all() and trace.acquisition.iloc[size:].eq("qLogEI").all(), folder
    assert trace.acquisition_score.iloc[:size].isna().all() and np.isfinite(trace.acquisition_score.iloc[size:]).all(), folder
    assert trace.dictionary_seed.iloc[:size].isna().all(), folder
    assert np.array_equal(trace.dictionary_seed.iloc[size:], seed * 10_000 + batch[size:]), folder
    assert count == cost == result["experiments"] == result["restricted_cost"], folder
    assert first_hit == result["first_hit_position"] and success == result["success"], folder
    assert result["status"] == ("success" if success else "budget_exhausted"), folder
    return dict(
        dataset=task.dataset, protocol=protocol, task=name, method=METHOD, seed=seed,
        success=success, cost=int(cost), first_hit_position=first_hit,
        selection_seconds=result["selection_seconds"], source=str(folder.relative_to(output)),
    )


def analyze():
    tasks, seeds, hashes = load_tasks()
    manifest = json.loads((OUTPUT / "provenance.json").read_text())
    assert manifest["reference_sha256"] == hashes
    assert hashlib.sha256(ORIGIN_SNAPSHOT.read_bytes()).hexdigest() == manifest["code_sha256"]
    records = [
        validate_campaign(name, task, protocol, seed)
        for name, task in tasks.items() for protocol in task.protocols for seed in seeds
    ]
    assert len(records) == manifest["planned_campaigns"] == 1500
    bodi = pd.DataFrame(records)
    bodi["first_hit_position"] = bodi.first_hit_position.astype("Int64")

    hte_path = HTE / "final/task_costs.csv"
    ir_path = IR / "final/per_seed_results.csv"
    hte = pd.read_csv(hte_path, float_precision="round_trip")
    ir = pd.read_csv(ir_path, float_precision="round_trip").rename(columns={"restricted_cost": "cost"})
    ir = ir.assign(dataset="Ir-Br", protocol="A", task="IR")
    keys = ["dataset", "protocol", "task", "method", "seed"]
    columns = [*keys, "success", "cost"]
    costs = pd.concat([hte[columns], ir[columns], bodi[columns]], ignore_index=True)
    assert len(hte) == 12600 and len(ir) == 800 and not costs.duplicated(keys).any()

    summary, tests, curves = [], [], []
    for (dataset, protocol), group in costs.groupby(["dataset", "protocol"], sort=False):
        n_tasks = sum(task.dataset == dataset for task in tasks.values())
        budget = next(task.budget for task in tasks.values() if task.dataset == dataset)
        units = group.groupby(["method", "seed"], sort=False).agg(
            cost_sum=("cost", "sum"), successes=("success", "sum"), count=("task", "size"),
        )
        synbo = units.loc["SynBO"].sort_index()
        for method, data in group.groupby("method", sort=False):
            current = units.loc[method].sort_index()
            assert current.index.tolist() == seeds and current["count"].eq(n_tasks).all()
            mean = current.cost_sum.mean() / n_tasks
            summary.append(dict(
                dataset=dataset, protocol=protocol, method=method, seeds=len(seeds),
                tasks_per_seed=n_tasks, mean_experiments=mean,
                success_rate=current.successes.mean() / n_tasks,
            ))
            hits = data.loc[data.success, "cost"].to_numpy(dtype=int)
            rates = np.bincount(hits, minlength=budget + 1).cumsum() / len(data)
            assert np.isclose(budget - rates[:-1].sum(), mean)
            curves.extend(dict(dataset=dataset, protocol=protocol, method=method, experiments=n, rate=rate)
                          for n, rate in enumerate(rates))
            if method != "SynBO":
                delta = current.cost_sum.to_numpy(dtype=int) - synbo.cost_sum.to_numpy(dtype=int)
                tests.append(dict(
                    dataset=dataset, protocol=protocol, comparator=method, seeds=len(seeds),
                    mean_extra_experiments_vs_synbo=delta.mean() / n_tasks,
                    **signed_rank_exact(delta),
                ))

    summary = pd.DataFrame(summary)
    tests = pd.DataFrame(tests)
    families = np.where(tests.dataset.eq("Ir-Br"), "Ir-Br", "HTE " + tests.protocol)
    for _, family in tests.groupby(families):
        tests.loc[family.index, "p_holm"] = holm(family.p_raw)
        tests.loc[family.index, "holm_family_size"] = len(family)
    tests["holm_family_size"] = tests.holm_family_size.astype(int)

    hte_tests = pd.read_csv(HTE / "final/significance_exact.csv", float_precision="round_trip")
    ir_tests = pd.read_csv(IR / "final/significance_exact.csv", float_precision="round_trip")
    archived = pd.concat([hte_tests, ir_tests.assign(dataset="Ir-Br", protocol="A")], ignore_index=True)
    replay = archived.merge(tests, on=["dataset", "protocol", "comparator"], suffixes=("_old", "_new"),
                            validate="one_to_one")
    assert len(replay) == len(archived)
    np.testing.assert_allclose(replay.p_raw_new, replay.p_raw_old, rtol=1e-12, atol=1e-16)

    verification = dict(
        validated_bodi_campaigns=len(bodi), validated_experiments=int(bodi.cost.sum()),
        reproduced_baseline_raw_pvalues=len(replay),
        baseline_costs_sha256={str(p.relative_to(OUTPUT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (hte_path, ir_path)},
        checks=["candidate identity and objective", "paired starting points", "unique experiments",
                "full batches", "finite acquisition", "first qualifying batch or full budget"],
    )
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        final = Path(temporary) / "final"
        final.mkdir()
        for name, table in (("summary", summary), ("bodi_campaigns", bodi), ("paired_significance", tests),
                            ("attainment", pd.DataFrame(curves))):
            table.to_csv(final / f"{name}.csv", index=False)
        (final / "validation.json").write_text(json.dumps(verification, indent=2) + "\n")
        final.rename(OUTPUT / "final")
    print(summary[summary.method.eq(METHOD)].to_string(index=False))


if __name__ == "__main__":
    analyze()
