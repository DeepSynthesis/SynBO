"""Compare paired first-attainment costs under a 100-experiment budget."""
from importlib.metadata import version
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import replay as study
from significance import holm, signed_rank_exact

DATASETS = ("B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers")


def collect():
    study.load_cases(study.CASES)
    old_path = study.previous.HERE / "results/target_trajectories.csv"
    old_protocol = study.previous.HERE / "results/protocol.json"
    for name, digest in json.loads(old_protocol.read_text())["sha256"].items():
        if study.sha(study.previous.ROOT / name) != digest:
            raise ValueError(f"Reference study source or input has changed: {name}")
    old = pd.read_csv(old_path).sort_values("position").groupby(["dataset", "seed", "arm"])
    campaigns = []
    traces = []
    manifest = {}
    hashes = {}
    reference_checks = {}
    for case in study.CASES:
        task, info, case_hashes, cache = study.TASKS[case]
        manifest[case] = info
        hashes.update(case_hashes)
        q = info["initial_and_batch_size"]
        for seed in study.SEEDS:
            for arm in study.ARMS:
                if case in study.previous.CASES:
                    group = old.get_group((case, seed, arm))
                    ids = pd.Index(task["candidate_ids"]).get_indexer(group.candidate_id).tolist()
                    if min(ids) < 0:
                        raise ValueError("Invalid archived candidate")
                    np.testing.assert_array_equal(group.yield_pct, task["outcomes"][ids, 0])
                    source = "previous_paired_replay"
                else:
                    record = json.loads((cache / f"{arm}_{seed}.json").read_text())
                    ids = record["positions"]
                    expected = (len(ids) // q - 1) * task["outcomes"].shape[1]
                    if record["audited_fits"] != expected:
                        raise ValueError(f"Missing model fit audits in {case}, {arm}, {seed}")
                    source = "new_paired_replay"
                    if arm == "full":
                        proto = "B" if q == 5 else "A"
                        path = study.bench.OUT_ROOT / "order_2" / case / proto / f"seed_{seed:03d}" / "trajectory.json"
                        archived = json.loads(path.read_text())
                        reference_checks.setdefault(case, []).append(archived == ids[:100])
                first = study.validate_ids(case, seed, ids)
                dataset = "B-H" if case in study.BH else case
                key = dict(dataset=dataset, case=case, seed=seed, arm=arm)
                campaigns.append(dict(**key, source=source, batch_size=q, first_hit_position=first,
                                      experiments=len(ids), hit_by_100=len(ids) <= 100, cost_at_100=min(100, len(ids))))
                pos = np.arange(len(ids))
                traces.append(pd.DataFrame(dict(**key, position=pos + 1, batch=pos // q,
                    candidate_id=task["candidate_ids"][ids], meets_target=task["hit_mask"][ids])))
    campaigns = pd.DataFrame(campaigns)
    traces = pd.concat(traces, ignore_index=True)
    if campaigns.duplicated(["case", "seed", "arm"]).any() or len(campaigns) != 1000:
        raise ValueError("Incomplete six-dataset matrix")
    if traces.groupby(["case", "seed", "arm"]).ngroups != 1000 or len(traces) != campaigns.experiments.sum():
        raise ValueError("Trajectory/campaign ledger mismatch")
    hashes.update({str(p.relative_to(study.previous.ROOT)): study.sha(p) for p in (old_path, old_protocol)})
    protocol = dict(datasets=manifest, input_and_implementation_sha256=hashes, seeds=list(study.SEEDS),
        matched_archived_full_trajectory_prefixes={case: sum(matches) for case, matches in reference_checks.items()},
        arms=list(study.ARMS), primary="min(first qualifying batch-end count including starts, 100) per campaign",
        success="first qualifying batch ends at or before experiment 100; later attainment counts as a budget miss",
        reference_budget=100, dataset_weighting="cap each campaign before averaging the five B-H subtasks within seed",
        analysis="fixed minus full, paired seed bootstrap percentile 95% CI (20000, seed 20261123), "
                 "exact two-sided Pratt signed-rank on per-seed sums, Holm across six datasets",
        search="native order-2 HCGP; fixed arm freezes every block lengthscale at native initialization",
        acquisition="128 Sobol samples, qLogEI for single objective; dye_lasers: native tiny qLogEHVI, 32 Sobol samples",
        hardware="CPU: B-H, Ir-Br, Suzuki, CHA; CUDA: TrpB acquisition, dye_lasers training and acquisition",
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=study.previous.ROOT, text=True).strip(),
        python=sys.version.split()[0], packages={p: version(p) for p in
            ("torch", "gpytorch", "botorch", "numpy", "pandas", "scipy", "scikit-learn", "triton")})
    return campaigns, traces, protocol


def effects(campaigns):
    np.testing.assert_array_equal(campaigns.cost_at_100, campaigns.experiments.clip(upper=100))
    np.testing.assert_array_equal(campaigns.hit_by_100, campaigns.experiments.le(100))
    rows = []
    for dataset in DATASETS:
        sub = campaigns[campaigns.dataset.eq(dataset)]
        k = 5 if dataset == "B-H" else 1
        groups = sub.groupby(["seed", "arm"]).cost_at_100
        counts = groups.size()
        if len(counts) != 2 * len(study.SEEDS) or not counts.eq(k).all():
            raise ValueError("Incomplete paired seed or subtask")
        wide = groups.sum().unstack()
        summed = (wide.fixed_lengthscales - wide.full).to_numpy()
        delta = summed / k
        rng = np.random.default_rng(20261123)
        boot = rng.choice(delta, (20000, len(delta)), replace=True).mean(axis=1)
        low, high = np.quantile(boot, [.025, .975])
        full = sub[sub.arm.eq("full")]
        fixed = sub[sub.arm.eq("fixed_lengthscales")]
        rows.append(dict(dataset=dataset, budget=100, paired_seeds=len(delta), trajectories_per_arm=len(full),
            learned_mean=full.cost_at_100.mean(), fixed_mean=fixed.cost_at_100.mean(),
            learned_seed_median=wide.full.median()/k, fixed_seed_median=wide.fixed_lengthscales.median()/k,
            delta_fixed_minus_learned=delta.mean(), ci95_low=low, ci95_high=high,
            fixed_faster=int((delta < 0).sum()), tied=int((delta == 0).sum()), fixed_slower=int((delta > 0).sum()),
            learned_hits_100=int(full.hit_by_100.sum()), fixed_hits_100=int(fixed.hit_by_100.sum()),
            learned_capped_mean_100=full.cost_at_100.mean(), fixed_capped_mean_100=fixed.cost_at_100.mean(),
            p_raw=signed_rank_exact(summed)["p_raw"]))
    summary = pd.DataFrame(rows)
    summary["p_holm"] = holm(summary.p_raw.to_numpy())
    return summary


def figure(summary, path):
    fig, ax = plt.subplots(figsize=(7.1, 3.6))
    for i, row in enumerate(summary.itertuples()):
        ax.plot([row.ci95_low, row.ci95_high], [i, i], lw=2.0, color="#36757F")
        ax.scatter(row.delta_fixed_minus_learned, i, color="#163D52", s=32, zorder=3)
    ax.axvline(0, color="#555", ls=":", lw=1.2)
    ax.set_yticks(range(len(summary)), summary.dataset)
    ax.invert_yaxis()
    ax.set_title("Change in experiments to first target (100-experiment cap)", loc="left")
    ax.set_xlabel("Fixed minus learned lengthscales (experiments, paired 95% CI)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    campaigns, traces, protocol = collect()
    out = study.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    summary = effects(campaigns)
    campaigns.to_csv(out / "campaigns.csv", index=False)
    traces.to_csv(out / "trajectories.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(out / "summary.csv", index=False)
    by_case = campaigns.groupby(["case", "arm"]).agg(n=("cost_at_100", "size"), mean=("cost_at_100", "mean"),
        median=("cost_at_100", "median"), maximum=("cost_at_100", "max"), sd=("cost_at_100", "std"),
        hits_100=("hit_by_100", "sum"))
    by_case.to_csv(out / "by_case.csv")
    study.bench.write_json(out / "protocol.json", protocol)
    figure(summary, out / "effects.png")
    print(f"Verified {len(campaigns)} campaigns, {len(traces)} observations")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
