"""Validate Ir-Br trajectories and add TabPFN to the paired benchmark comparison."""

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

from analyze_top05 import METHODS_COLOR, attainment, validate_run
from run_benchmark import HERE
from run_irbr import load_irbr_design
from run_top05 import METHOD, result_directory


def read_tabpfn(reference, output, design):
    spec = design["tasks"]["IR"]
    size = design["protocols"]["A"]["batch"]
    budget = design["budget"]
    threshold = spec["threshold"]
    source = pd.read_csv(reference / "inputs/IR/candidates.csv", float_precision="round_trip").set_index("candidate_id")
    starts = json.loads((reference / "inputs/IR/initial_ids.json").read_text())
    assert np.quantile(source[spec["target"]], design["target_quantile"], method="linear") == threshold
    assert source[spec["target"]].ge(threshold).sum() == 3
    rows = []
    for seed in design["seeds"]:
        folder = result_directory(output, "A", "IR", seed)
        result = validate_run(folder, starts[str(seed)]["A"], source, spec["target"], threshold, size, budget)
        assert (result["protocol"], result["task"], result["method"], result["seed"]) == ("A", "IR", METHOD, seed)
        assert result["frozen_features"] == design["tabpfn_frozen_features"]["IR"]
        assert result["ignore_pretraining_limits"] is True
        observations = pd.read_csv(folder / "trajectory.csv", float_precision="round_trip").outcome.to_numpy()
        qualifying = np.flatnonzero(observations >= threshold)
        first_hit = int(qualifying[0]) + 1 if result["success"] else None
        rows.append(dict(method=METHOD, seed=seed, success=result["success"],
                         experiments=result["experiments"], restricted_cost=result["restricted_cost"],
                         first_hit_position=first_hit, restricted_first_hit_position=first_hit or budget,
                         best_rate_constant=observations.max(), preserved_result=False))
    return pd.DataFrame(rows)


def compare(detail, methods, reference):
    counts = detail.pivot(index="seed", columns="method", values="restricted_cost").reindex(columns=methods)
    assert counts.index.tolist() == list(range(1, 101)) and not counts.isna().any().any()
    assert (counts.ge(2) & counts.le(100) & counts.mod(2).eq(0)).all().all()
    baseline = pd.read_csv(reference / "paired_experiment_counts.csv").set_index("seed").sort_index()
    pd.testing.assert_frame_equal(counts[baseline.columns], baseline, check_names=False)
    assert detail.loc[~detail.success, "restricted_cost"].eq(100).all()

    stats = runpy.run_path(str(HERE.parents[1] / "utils/significance.py"))
    assert stats["validate_test"]() == 4
    results, differences = [], []
    for method in methods[1:]:
        delta = (counts[method] - counts["SynBO"]).astype(int)
        results.append(dict(comparator=method, paired_seeds=len(counts),
                            synbo_mean=counts["SynBO"].mean(), comparator_mean=counts[method].mean(),
                            mean_extra_experiments_vs_synbo=delta.mean(), synbo_fewer_pairs=delta.gt(0).sum(),
                            equal_pairs=delta.eq(0).sum(), synbo_more_pairs=delta.lt(0).sum(),
                            **stats["signed_rank_exact"](delta)))
        differences.append(pd.DataFrame(dict(comparator=method, seed=counts.index, synbo_cost=counts["SynBO"],
                                             comparator_cost=counts[method], difference_comparator_minus_synbo=delta)))
    results = pd.DataFrame(results)
    old = pd.read_csv(reference / "baseline_significance_exact.csv", float_precision="round_trip")
    replay = old.merge(results, on="comparator", suffixes=("_old", "_new"), validate="one_to_one")
    assert len(replay) == 6
    np.testing.assert_allclose(replay.p_raw_old, replay.p_raw_new, rtol=1e-12, atol=1e-16)
    results["p_holm"] = stats["holm"](results.p_raw)
    results["holm_family_size"] = len(results)
    results["significant_holm"] = results.p_holm.lt(.05)
    results["stars_holm"] = results.p_holm.map(stats["stars"])
    return counts, results, pd.concat(differences, ignore_index=True)


def plot_comparison(curves, summary, methods, output):
    palette = dict(zip(methods, METHODS_COLOR))
    palette[METHOD] = "#253147"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
    for method in methods:
        frame = curves[curves.method.eq(method)]
        lw = 2.0 if method in ("SynBO", METHOD) else 1.3
        left.step(frame.experiments, frame.rate, where="post", label=method,
                  color=palette[method], lw=lw, linestyle="--" if method == METHOD else "-")
        left.fill_between(frame.experiments, frame.ci95_low, frame.ci95_high,
                          step="post", color=palette[method], alpha=.05)
    left.set(xlim=(0, 100), ylim=(0, 1.02), xlabel="Completed experiments", ylabel="Top 0.1% attainment rate")
    left.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    left.grid(alpha=.15)
    ordered = summary.sort_values("mean_experiments", ascending=False)
    bars = right.barh(ordered.method, ordered.mean_experiments, color=[palette[n] for n in ordered.method])
    right.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    right.set(xlim=(0, 112), xticks=[0, 25, 50, 75, 100], xlabel="Mean experiments to target")
    right.grid(axis="x", alpha=.15)
    right.set_axisbelow(True)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ir-Br | Top 0.1% | 100 paired seeds", fontweight="bold")
    fig.text(.5, .018, "Initial 2, batch 2, budget 100. First qualifying full batch counts in cost; failures count as 100.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .94))
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("svg", "png"):
        fig.savefig(output / f"irbr_top01_comparison.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(output):
    reference = output / "reference"
    manifest = json.loads((output / "provenance.json").read_text())
    for name, digest in manifest["reference_sha256"].items():
        path = reference / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    design = load_irbr_design(reference)
    baseline = pd.read_csv(reference / "per_seed_results.csv", float_precision="round_trip")
    assert not baseline[["method", "seed"]].duplicated().any()
    methods = [*json.loads((reference / "config.json").read_text())["methods"].values(), METHOD]
    new = read_tabpfn(reference, output, design)
    assert len(baseline) == 700 and len(new) == 100
    detail = pd.concat([baseline, new], ignore_index=True)
    counts, comparisons, differences = compare(detail, methods, reference)
    summary = detail.groupby("method").agg(
        seeds=("seed", "size"), successes=("success", "sum"), success_rate=("success", "mean"),
        mean_experiments=("restricted_cost", "mean"), std_experiments=("restricted_cost", "std"),
        median_experiments=("restricted_cost", "median"),
    ).reindex(methods).reset_index()
    original = pd.read_csv(reference / "summary.csv", float_precision="round_trip")
    replay = original.merge(summary, on="method", suffixes=("_old", "_new"), validate="one_to_one")
    assert len(replay) == 7
    np.testing.assert_allclose(replay.mean_experiments_old, replay.mean_experiments_new, rtol=0, atol=1e-12)
    curves = attainment(detail.assign(protocol="A", dataset="Ir-Br", task="IR", cost=detail.restricted_cost), design)

    with TemporaryDirectory(dir=output) as temporary:
        final = Path(temporary) / "final"
        final.mkdir()
        tables = {"per_seed_results": detail, "summary": summary, "paired_differences": differences,
                  "paired_experiment_counts": counts.reset_index(), "significance_exact": comparisons, "attainment": curves}
        for name, table in tables.items():
            table.to_csv(final / f"{name}.csv", index=False)
        plot_comparison(curves, summary, methods, final)
        (final / "validation.json").write_text(json.dumps(dict(
            tabpfn_validated_campaigns=len(new), reference_campaigns=len(baseline),
            reference_means_reproduced=len(replay), reference_raw_pvalues_reproduced=6,
            holm_family_size=len(comparisons), threshold=design["tasks"]["IR"]["threshold"],
            frozen_features=design["tabpfn_frozen_features"]["IR"],
        ), indent=2) + "\n")
        final.rename(output / "final")
    print(summary.to_string(index=False), flush=True)
    print(comparisons[comparisons.comparator.eq(METHOD)].to_string(index=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
