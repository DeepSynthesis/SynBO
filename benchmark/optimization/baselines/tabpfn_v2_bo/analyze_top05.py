"""Validate TabPFN runs and update the existing Top 0.5% A/B comparisons."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_benchmark import DATASETS, HERE
from run_top05 import METHOD, V2_FEATURE_LIMIT, load_design, result_directory


KEYS = ["protocol", "dataset", "method", "seed"]
METHODS_COLOR = ["#1768ac", "#e07b39", "#6b4c9a", "#279c90", "#bf4b65", "#7f993c", "#777777", "#ad8d56", "#253147"]


def validate_run(folder, initial, source, target, threshold, batch_size, budget):
    result = json.loads((folder / "result.json").read_text())
    trace = pd.read_csv(folder / "trajectory.csv", float_precision="round_trip")
    n = len(trace)
    outcome = trace.outcome.to_numpy()
    qualifying = np.flatnonzero(outcome >= threshold)
    success = bool(qualifying.size)
    expected_cost = (qualifying[0] // batch_size + 1) * batch_size if success else budget
    batches = np.arange(n) // batch_size
    assert 0 < n <= budget and n % batch_size == 0, folder
    assert trace.candidate_id.is_unique, folder
    assert trace.candidate_id.iloc[:batch_size].tolist() == initial == result["initial_ids"], folder
    assert np.array_equal(outcome, source.loc[trace.candidate_id, target]), folder
    assert np.array_equal(trace.best_so_far, np.maximum.accumulate(outcome)), folder
    assert np.array_equal(trace.experiment, np.arange(1, n + 1)), folder
    assert np.array_equal(trace.batch, batches) and np.array_equal(trace.batch_end, (batches+1)*batch_size), folder
    assert trace.acquisition.iloc[:batch_size].eq("initial").all(), folder
    assert trace.acquisition.iloc[batch_size:].isin(["EI", "constant_target_random"]).all(), folder
    assert np.isfinite(trace.acquisition_score.iloc[batch_size:]).all(), folder
    assert result["threshold"] == threshold and result["batch_size"] == batch_size, folder
    assert n == expected_cost == result["experiments"] == result["restricted_cost"], folder
    assert result["success"] == success, folder
    assert result["status"] == ("success" if success else "budget_exhausted"), folder
    return result


def read_tabpfn(reference, output, design, reused_bh=False):
    records = []
    for task, spec in design["tasks"].items():
        data = reference / "inputs" / task
        source = pd.read_csv(data / "candidates.csv", float_precision="round_trip").set_index("candidate_id")
        starts = json.loads((data / "initial_ids.json").read_text())
        target = spec["target"]
        frozen = design.get("tabpfn_frozen_features", {}).get(task)
        threshold = float(np.quantile(source[target].to_numpy(np.float64), .995, method="linear"))
        assert threshold == spec["threshold"]
        for protocol, pspec in design["protocols"].items():
            for seed in design["seeds"]:
                folder = result_directory(output, protocol, task, seed)
                initial = starts[str(seed)][protocol]
                result = validate_run(folder, initial, source, target, threshold, pspec["batch"], design["budget"])
                assert (result["protocol"], result["task"], result["method"], result["seed"]) == (protocol, task, METHOD, seed)
                if frozen is not None:
                    assert result["frozen_features"] == frozen, folder
                    assert result["ignore_pretraining_limits"] == (frozen["varying_columns"] > V2_FEATURE_LIMIT), folder
                records.append(dict(
                    protocol=protocol, dataset="B-H" if task.startswith("BH") else task,
                    task=task, method=METHOD, seed=seed, success=result["success"],
                    experiments=result["experiments"], cost=result["restricted_cost"],
                    descriptor=frozen["descriptor"] if frozen is not None else DATASETS[spec["dataset"]].descriptor_suffix,
                    source=str(folder.relative_to(output)), reused=reused_bh and task.startswith("BH"),
                    selection_seconds=result["selection_seconds"],
                ))
    return pd.DataFrame(records)


def aggregate(costs, methods, stats):
    units = costs.groupby(KEYS, sort=False).agg(
        cost_sum=("cost", "sum"), task_count=("task", "size"), success_fraction=("success", "mean"),
    ).reset_index()
    units["cost"] = units.cost_sum / units.task_count
    assert units.task_count.eq(np.where(units.dataset.eq("B-H"), 5, 1)).all()
    summary, tests = [], []
    for (protocol, dataset), group in units.groupby(["protocol", "dataset"], sort=False):
        baseline = group[group.method.eq("SynBO")].set_index("seed").sort_index()
        for method in methods:
            current = group[group.method.eq(method)].set_index("seed").sort_index()
            assert current.index.tolist() == baseline.index.tolist() == list(range(1, 101))
            size = int(current.task_count.iloc[0])
            summary.append(dict(
                protocol=protocol, dataset=dataset, method=method, paired_seeds=100,
                substrates_per_seed=size, mean_experiments=current.cost.mean(),
                mean_success_fraction=current.success_fraction.mean(),
            ))
            if method == "SynBO":
                continue
            difference = current.cost_sum.to_numpy(int) - baseline.cost_sum.to_numpy(int)
            tests.append(dict(
                protocol=protocol, dataset=dataset, comparator=method,
                synbo_mean=baseline.cost.mean(), comparator_mean=current.cost.mean(),
                paired_seeds=100, substrates_per_seed=size,
                mean_extra_experiments_vs_synbo=difference.mean() / size,
                **stats["signed_rank_exact"](difference),
            ))
    summary, tests = pd.DataFrame(summary), pd.DataFrame(tests)
    family = 3 * (len(methods)-1)
    for protocol, group in tests.groupby("protocol"):
        assert len(group) == family
        tests.loc[group.index, "p_holm"] = stats["holm"](group.p_raw)
    tests["holm_family_size"] = family
    for column in ("raw", "holm"):
        tests[f"stars_{column}"] = tests[f"p_{column}"].map(stats["stars"])
    return units, summary, tests


@lru_cache(maxsize=None)
def rate_ci(hits, total):
    ci = binomtest(hits, total).proportion_ci(confidence_level=.95, method="exact")
    return ci.low, ci.high


def dkw_mean_ci(values):
    epsilon = np.sqrt(np.log(40.0) / (2 * len(values)))
    points = np.unique(np.r_[0.0, values, 1.0])
    widths = np.diff(points)
    empirical = np.searchsorted(np.sort(values), points[:-1], side="right") / len(values)
    return (max(0., 1.-np.dot(np.minimum(1., empirical+epsilon), widths)),
            min(1., 1.-np.dot(np.maximum(0., empirical-epsilon), widths)))


def attainment(costs, design):
    rows = []
    budget = design["budget"]
    for (protocol, dataset, method), group in costs.groupby(["protocol", "dataset", "method"], sort=False):
        counts = group.pivot(index="seed", columns="task", values="cost").to_numpy()
        hits = group.pivot(index="seed", columns="task", values="success").to_numpy(bool)
        rates = []
        for n in range(budget+1):
            fractions = (hits & (counts <= n)).mean(axis=1)
            rate = float(fractions.mean())
            rates.append(rate)
            if n < design["protocols"][protocol]["initial"]:
                low, high = 0., 0.
            elif dataset == "B-H":
                low, high = dkw_mean_ci(fractions)
            else:
                low, high = rate_ci(int(fractions.sum()), len(fractions))
            rows.append(dict(protocol=protocol, dataset=dataset, method=method, experiments=n,
                             rate=rate, ci95_low=low, ci95_high=high))
        assert abs(budget - sum(rates[:-1]) - counts.mean()) < 1e-10
    return pd.DataFrame(rows)


def plot_curves(curves, design, methods, output):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    for protocol, spec in design["protocols"].items():
        frame = curves[curves.protocol.eq(protocol)]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
        for ax, dataset in zip(axes, ("B-H", "Suzuki", "CHA")):
            for method, color in zip(methods, METHODS_COLOR):
                c = frame[frame.dataset.eq(dataset) & frame.method.eq(method)]
                style = "--" if method == METHOD else "-"
                ax.step(c.experiments, c.rate, where="post", label=method, color=color, lw=1.8, linestyle=style)
                ax.fill_between(c.experiments, c.ci95_low, c.ci95_high, step="post", color=color, alpha=.05)
            frozen = design.get("tabpfn_frozen_features", {}).get(dataset)
            if dataset == "B-H":
                title = "B-H (equal mean of BH1–BH5)"
            elif frozen is not None:
                title = f"{dataset} ({frozen['descriptor']})"
            else:
                title = dataset
            ax.set(title=title, xlabel="Completed experiments per task", ylabel="Top 0.5% attainment rate",
                   xlim=(0, 100), ylim=(0, 1.02))
            ax.grid(alpha=.15)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .06), ncol=len(methods), frameon=False)
        fig.suptitle(f"Top 0.5% | Protocol {protocol} | {spec['initial']} initial, batch {spec['batch']} | budget 100 | 100 paired seeds")
        fig.text(.5, .018, "Pointwise 95% intervals: conservative DKW over B-H seed clusters, exact binomial for Suzuki and CHA.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .145, 1, .96))
        for suffix in ("png", "svg"):
            fig.savefig(output / f"protocol_{protocol}_attainment.{suffix}", dpi=220, bbox_inches="tight")
        plt.close(fig)
        frame.to_csv(output / f"protocol_{protocol}_curve.csv", index=False)


def plot_cost_table(table, corrected, output, family, descriptor_note):
    name = "holm_adjusted" if corrected else "uncorrected"
    table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(13.5, 5.7))
    ax.axis("off")
    heading = "Holm-adjusted" if corrected else "Unadjusted"
    fig.text(.5, .96, f"Mean experiments to top 0.5%: {heading}", ha="center", fontsize=17, weight="bold")
    fig.text(.5, .90, "100 paired seeds | B-H: average of 5 substrates within each seed | failures count as 100", ha="center", fontsize=10)
    labels = ["Method", "B-H | A", "Suzuki | A", "CHA | A", "B-H | B", "Suzuki | B", "CHA | B"]
    rendered = ax.table(cellText=table.values, colLabels=labels, cellLoc="center", colWidths=[.17]+[.138]*6, bbox=[0., .16, 1., .73])
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(11)
    for (row, _), cell in rendered.get_celld().items():
        cell.set_edgecolor("#DFE5EA")
        cell.set_linewidth(.6)
        if row == 0:
            cell.set_facecolor("#24516B")
            cell.set_text_props(color="white", weight="bold")
        elif row == 1:
            cell.set_facecolor("#E7EFF5")
            cell.set_text_props(weight="bold")
        elif row % 2:
            cell.set_facecolor("#F5F7FA")
    fig.text(.5, .095, "A: initial 2 / batch 2; B: initial 5 / batch 5; budget 100; costs include the full first qualifying batch.", ha="center", fontsize=9)
    fig.text(.5, .055, "Two-sided exact paired Wilcoxon (Pratt): * p<0.05; ** p<0.01; *** p<0.001; ns = not significant vs SynBO.", ha="center", fontsize=9)
    note = descriptor_note
    if corrected:
        note += f" Holm: {family} tests per protocol."
    fig.text(.5, .018, note, ha="center", fontsize=9)
    fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(output):
    reference = output / "reference"
    manifest = output / "provenance.json"
    provenance = {}
    if manifest.is_file():
        provenance = json.loads(manifest.read_text())
        repo = HERE.parents[3]
        for root, checks in ((reference, "reference_file_sha256"), (repo, "descriptor_sha256")):
            for relative, expected in provenance[checks].items():
                path = root / relative
                assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    design = load_design(reference)
    baseline = pd.read_csv(reference / "final/task_costs.csv", float_precision="round_trip")
    new = read_tabpfn(reference, output, design, reused_bh=provenance.get("reused_bh_campaigns") == 1000)
    assert len(baseline) == 11200 and len(new) == 1400
    costs = pd.concat((baseline, new), ignore_index=True)
    assert not costs.duplicated(["protocol", "task", "method", "seed"]).any()
    methods = [*design["methods"], METHOD]
    stats = runpy.run_path(str(reference / "reference_statistics.py"))
    stats["validate_test"]()
    units, summary, tests = aggregate(costs, methods, stats)
    old_means = pd.read_csv(reference / "final/mean_experiments.csv")
    old_means = old_means.merge(summary, on=KEYS[:-1], suffixes=("_old", "_new"), validate="one_to_one")
    np.testing.assert_allclose(old_means.mean_experiments_old, old_means.mean_experiments_new, rtol=0, atol=1e-10)
    np.testing.assert_allclose(old_means.mean_success_fraction_old, old_means.mean_success_fraction_new, rtol=0, atol=1e-10)
    old_tests = pd.read_csv(reference / "final/significance_exact.csv")
    old_tests = old_tests.merge(tests, on=["protocol", "dataset", "comparator"], suffixes=("_old", "_new"), validate="one_to_one")
    np.testing.assert_allclose(old_tests.p_raw_old, old_tests.p_raw_new, rtol=1e-12, atol=1e-16)
    assert len(old_means) == 48 and len(old_tests) == 42
    curves = attainment(costs, design)
    frozen = design.get("tabpfn_frozen_features", {})
    if frozen:
        descriptor_note = "TabPFN: DFT (B-H), frozen SynBO RDKit (Suzuki), frozen SynBO DFT (CHA)."
    else:
        descriptor_note = "TabPFN: DFT (B-H), qSPOC (Suzuki), xTB + conditions (CHA)."

    with TemporaryDirectory(dir=output) as temporary:
        final = Path(temporary) / "final"
        final.mkdir()
        for name, table in (("tabpfn_task_costs", new), ("task_costs", costs), ("seed_costs", units),
                            ("mean_experiments", summary), ("significance_exact", tests)):
            table.to_csv(final / f"{name}.csv", index=False, encoding="utf-8-sig")
        stats["presentation"].__globals__["METHODS"] = methods
        for corrected in (False, True):
            plot_cost_table(stats["presentation"](summary, tests, corrected), corrected, final, 24, descriptor_note)
        plot_curves(curves, design, methods, final)
        (final / "validation.json").write_text(json.dumps(dict(
            tabpfn_validated_campaigns=len(new), reference_campaigns=len(baseline),
            reference_means_reproduced=len(old_means), reference_uncorrected_pvalues_reproduced=len(old_tests),
            tabpfn_rerun_campaigns=int((~new.reused).sum()), tabpfn_reused_campaigns=int(new.reused.sum()),
            frozen_features=frozen,
            holm_tests_per_protocol=24, thresholds={k: v["threshold"] for k, v in design["tasks"].items()},
        ), indent=2) + "\n")
        final.rename(output / "final")
    print(summary[summary.method.eq(METHOD)].to_string(index=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
