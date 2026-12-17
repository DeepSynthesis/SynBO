"""Validate the completed descriptor BODi runs and update the four-dataset report."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import run_bodi as origin
import run_bodi_descriptors as run
from summarize_bodi import holm, signed_rank_exact, validate_campaign


REPORT = run.OUTPUT / "final/figures"
NAMES = {"B-H": "B–H", "Suzuki": "Suzuki", "CHA": "CHA", "Ir-Br": "Ir–Br"}
SETTINGS = [(d, p) for d in NAMES for p in ("A", "B") if (d, p) != ("Ir-Br", "B")]
KEYS = ["dataset", "protocol", "task", "method", "seed"]
METHOD_STYLE = {
    "SynBO": ("#123E75", "o"),
    "SynBO (std)": ("#537AA6", "v"),
    "BODi": ("#C05124", "s"),
    "TabPFN v2-BO": ("#7442A0", "D"),
    "EDBO+": ("#B92264", "^"),
    "Dragonfly": ("#8B6505", "<"),
    "Gryffin": ("#333333", "X"),
    "Greedy": ("#556735", "P"),
    "OFAT": ("#946659", ">"),
    "Random": ("#757A83", "h"),
}
KEY_METHODS = ("SynBO", "BODi", "TabPFN v2-BO")


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def collect_campaigns(tasks, seeds):
    records = []
    for name, task in tasks.items():
        for protocol in task.protocols:
            for seed in seeds:
                row = validate_campaign(name, task, protocol, seed, output=run.OUTPUT)
                meta = run.read_json(run.OUTPUT / row["source"] / "result.json")
                assert meta["descriptor_weight"] == run.DESCRIPTOR_WEIGHT, (name, protocol, seed)
                records.append(row)
    campaigns = pd.DataFrame(records)
    campaigns["first_hit_position"] = campaigns.first_hit_position.astype("Int64")
    return campaigns


def compare_paired(differences, n_tasks, bootstrap):
    """Use integer seed sums for exact ranks and seed averages for reporting."""
    delta = differences / n_tasks
    lower, upper = np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])
    result = signed_rank_exact(differences)
    result["rank_biserial_reference_advantage"] = result.pop("rank_biserial_synbo_advantage")
    return dict(
        mean_difference=float(delta.mean()), difference_ci_low=float(lower), difference_ci_high=float(upper),
        reference_lower_cost=int((delta > 0).sum()), comparator_lower_cost=int((delta < 0).sum()), **result,
    )


def summarize(campaigns, previous, tasks, seeds):
    summary, comparisons, versus_origin, curves = [], [], [], []
    bootstrap = np.random.default_rng(20261121).integers(0, len(seeds), (20_000, len(seeds)))
    for (dataset, protocol), group in campaigns.groupby(["dataset", "protocol"], sort=False):
        settings = [task for task in tasks.values() if task.dataset == dataset]
        n_tasks = len(settings)
        budget = settings[0].budget
        units = group.groupby(["method", "seed"], sort=False).agg(
            cost_sum=("cost", "sum"), hits=("success", "sum"), n=("task", "size"),
        )
        assert units.n.eq(n_tasks).all()
        synbo = units.loc["SynBO"].reindex(seeds).cost_sum.to_numpy(dtype=int)
        for method, data in group.groupby("method", sort=False):
            current = units.loc[method].reindex(seeds)
            assert current.n.eq(n_tasks).all() and len(data) == len(seeds) * n_tasks
            mean = current.cost_sum.mean() / n_tasks
            rate = current.hits.mean() / n_tasks
            summary.append(dict(
                dataset=dataset, protocol=protocol, method=method, seeds=len(seeds),
                tasks_per_seed=n_tasks, campaigns=len(data), mean_experiments=mean, success_rate=rate,
            ))
            hit_costs = data.loc[data.success, "cost"].to_numpy(dtype=int)
            attainment = np.bincount(hit_costs, minlength=budget + 1).cumsum() / len(data)
            assert np.isclose(budget - attainment[:-1].sum(), mean) and np.isclose(attainment[-1], rate)
            curves.extend(dict(dataset=dataset, protocol=protocol, method=method, experiments=n, attainment=probability)
                          for n, probability in enumerate(attainment))
            if method != "SynBO":
                delta = current.cost_sum.to_numpy(dtype=int) - synbo
                comparisons.append(dict(
                    dataset=dataset, protocol=protocol, comparator=method, reference="SynBO", seeds=len(seeds),
                    **compare_paired(delta, n_tasks, bootstrap),
                ))
            if method == run.METHOD:
                old = previous.loc[previous.dataset.eq(dataset) & previous.protocol.eq(protocol)]
                old = old.groupby("seed").agg(cost_sum=("cost", "sum"), hits=("success", "sum"), n=("task", "size"))
                old = old.reindex(seeds)
                assert old.n.eq(n_tasks).all()
                delta = current.cost_sum.to_numpy(dtype=int) - old.cost_sum.to_numpy(dtype=int)
                versus_origin.append(dict(
                    dataset=dataset, protocol=protocol, comparator=run.METHOD, reference=run.ORIGIN_METHOD,
                    seeds=len(seeds), mean_bodi=mean, mean_bodi_origin=old.cost_sum.mean() / n_tasks,
                    attainment_bodi=rate, attainment_bodi_origin=old.hits.mean() / n_tasks,
                    **compare_paired(delta, n_tasks, bootstrap),
                ))

    tests = pd.DataFrame(comparisons)
    tests["holm_family"] = np.where(tests.dataset.eq("Ir-Br"), "Ir-Br A", "HTE " + tests.protocol)
    assert tests.groupby("holm_family").size().to_dict() == {"HTE A": 27, "HTE B": 27, "Ir-Br A": 8}
    for _, family in tests.groupby("holm_family"):
        tests.loc[family.index, "p_holm"] = holm(family.p_raw)
    assert not tests.p_holm.isna().any()
    origin_tests = pd.DataFrame(versus_origin)
    origin_tests["p_holm"] = holm(origin_tests.p_raw)
    assert len(summary) == 69 and len(origin_tests) == 7
    return pd.DataFrame(summary), tests, pd.DataFrame(curves), origin_tests


def verify_baseline_statistics(tests):
    hte = read_csv(origin.HTE / "final/significance_exact.csv")
    ir = read_csv(origin.IR / "final/significance_exact.csv").assign(dataset="Ir-Br", protocol="A")
    archived = pd.concat([hte, ir], ignore_index=True)
    replay = tests.loc[tests.comparator.ne(run.METHOD)].merge(
        archived, on=["dataset", "protocol", "comparator"], suffixes=("_new", "_archive"), validate="one_to_one",
    )
    assert len(replay) == len(archived) == 55
    np.testing.assert_allclose(replay.p_raw_new, replay.p_raw_archive, rtol=1e-12, atol=1e-28)
    return len(replay)


def markdown_table(summary):
    cell = summary.set_index(["method", "dataset", "protocol"])
    minima = summary.groupby(["dataset", "protocol"]).mean_experiments.min()
    rows = [
        "| Method | " + " | ".join(f"{NAMES[d]} {p}" for d, p in SETTINGS) + " |",
        "|---|" + "---:|" * len(SETTINGS),
    ]
    for method in METHOD_STYLE:
        entries = [method]
        for dataset, protocol in SETTINGS:
            key = method, dataset, protocol
            if key not in cell.index:
                assert key == ("Greedy", "Ir-Br", "A")
                entries.append("—")
                continue
            row = cell.loc[key]
            cost = f"{row.mean_experiments:.2f}"
            if row.mean_experiments == minima.loc[dataset, protocol]:
                cost = f"**{cost}**"
            entries.append(f"{cost} / {100 * row.success_rate:g}%")
        rows.append("| " + " | ".join(entries) + " |")
    return "\n".join(rows) + "\n"


def style():
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8.2,
        "axes.labelsize": 8.6, "axes.titlesize": 9.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#81909E", "axes.linewidth": .65,
        "text.color": "#1C2A38", "axes.labelcolor": "#1C2A38", "xtick.color": "#314457",
        "ytick.color": "#314457", "legend.frameon": False, "svg.fonttype": "none",
        "savefig.facecolor": "white", "lines.linestyle": "-", "grid.linestyle": "-",
    })


def save_figure(fig, folder, stem):
    for extension in ("svg", "png"):
        fig.savefig(folder / f"{stem}.{extension}", dpi=330)
    plt.close(fig)
    root = ET.parse(folder / f"{stem}.svg").getroot()
    assert all("stroke-dasharray" not in str(element.attrib) for element in root.iter()), stem
    labels = " ".join(root.itertext()).lower()
    assert "one-hot" not in labels and "bodi-origin" not in labels, stem


def attainment_figure(curves, protocol, folder):
    current = curves[curves.protocol.eq(protocol)]
    datasets = [dataset for dataset in NAMES if dataset in set(current.dataset)]
    nrows, ncols = (2, 2) if protocol == "A" else (1, 3)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.16, 4.68 if protocol == "A" else 3.04),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.105, right=.982, bottom=.21 if protocol == "A" else .33,
                        top=.87 if protocol == "A" else .79, hspace=.45, wspace=.20)
    batch = 2 if protocol == "A" else 5
    fig.text(.105, .975, f"Protocol {protocol}  ·  {batch} initial experiments / {batch} per batch",
             va="top", fontsize=9.2, fontweight="bold")
    for i, (dataset, axis) in enumerate(zip(datasets, axes.flat)):
        target = "top 0.1% relative rate" if dataset == "Ir-Br" else "top 0.5% yield"
        axis.set_title(f"{'abcd'[i]}   {NAMES[dataset]}", loc="left", fontweight="bold", pad=7)
        axis.set_title(target, loc="right", color="#526678", fontsize=7.4, pad=7)
        for j, (method, (color, marker)) in reversed(list(enumerate(METHOD_STYLE.items()))):
            series = current.loc[current.dataset.eq(dataset) & current.method.eq(method)]
            if series.empty:
                assert dataset == "Ir-Br" and method == "Greedy"
                continue
            series = series.loc[series.experiments.mod(batch).eq(0)].sort_values("experiments")
            mark_step = 24 // batch
            marker_positions = list(range(2 + j % (mark_step - 1), len(series) - 1, mark_step))
            axis.step(series.experiments, 100 * series.attainment, where="post", color=color,
                      lw=1.55 if method in KEY_METHODS else 1, linestyle="-",
                      marker=marker, markersize=2.75, markevery=marker_positions, markeredgewidth=.55,
                      markerfacecolor=color if method in KEY_METHODS else "white",
                      zorder=4 if method in KEY_METHODS else 3)
        axis.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
        axis.grid(axis="y", color="#D8E0E7", linewidth=.55, linestyle="-")
        axis.set_axisbelow(True)
        axis.tick_params(length=3)
    fig.supxlabel("Completed experiments", x=.548, y=.128 if protocol == "A" else .208, fontsize=8.8)
    fig.supylabel("Campaigns reaching target (%)", x=.021, y=.57 if protocol == "A" else .61, fontsize=8.8)
    handles = [
        Line2D([0], [0], label=method, color=color, marker=marker, markersize=3.4, markeredgewidth=.65,
               markerfacecolor=color if method in KEY_METHODS else "white", linestyle="-",
               lw=1.55 if method in KEY_METHODS else 1)
        for method, (color, marker) in METHOD_STYLE.items()
    ]
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(.53, .017 if protocol == "A" else .021),
               fontsize=7.3, handlelength=2, columnspacing=1.23, labelspacing=.55)
    stem = "bodi_attainment_q2" if protocol == "A" else "bodi_attainment_q5"
    save_figure(fig, folder, stem)


def difference_figure(tests, folder):
    methods = ("BODi", "TabPFN v2-BO")
    key = tests.loc[tests.comparator.isin(methods)].set_index(["dataset", "protocol", "comparator"])
    fig, ax = plt.subplots(figsize=(7.16, 3.78))
    fig.subplots_adjust(left=.19, right=.98, top=.96, bottom=.275)
    ax.axvline(0, color="#617181", lw=.75, linestyle="-")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E6ED", linewidth=.55, linestyle="-")
    for y, (dataset, protocol) in enumerate(SETTINGS):
        if y % 2 == 0:
            ax.axhspan(y - .5, y + .5, color="#F4F7FA", lw=0, zorder=0)
        for offset, method in zip((-.17, .17), methods):
            row = key.loc[dataset, protocol, method]
            color, marker = METHOD_STYLE[method]
            ax.hlines(y + offset, row.difference_ci_low, row.difference_ci_high, color=color,
                      linewidth=1.15, linestyles="solid")
            ax.plot(row.mean_difference, y + offset, marker=marker, ms=4.7,
                    mfc=color if row.p_holm < .05 else "white", mec=color, mew=.9, linestyle="-")
    ax.set_yticks(range(len(SETTINGS)), [f"{NAMES[d]} {p}" for d, p in SETTINGS])
    ax.set_ylim(len(SETTINGS) - .5, -.5)
    ax.set_xlim(min(-5, key.difference_ci_low.min() - 1.5), max(10, key.difference_ci_high.max() + 1.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("Mean difference in experiments (comparator − SynBO)")
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([0], [0], label=m, color=METHOD_STYLE[m][0], marker=METHOD_STYLE[m][1],
               lw=1.15, ms=4.7, linestyle="-") for m in methods
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.56, .104), ncol=2, fontsize=8)
    fig.text(.19, .056, "Bars show 95% paired bootstrap intervals. Filled markers indicate Holm-adjusted P < 0.05.",
             color="#526678", fontsize=7.3)
    fig.text(.19, .023, "Holm families include 27 HTE A, 27 HTE B and 8 Ir–Br A comparisons.",
             color="#526678", fontsize=7.3)
    save_figure(fig, folder, "bodi_paired_differences")


def main():
    tasks, seeds, hashes = origin.load_tasks()
    manifest = run.read_json(run.OUTPUT / "provenance.json")
    replay = run.read_json(run.OUTPUT / "lambda0_verification.json")
    assert replay["exact_trajectory_and_stop"] and replay["campaigns"] == 30
    assert manifest["reference_sha256"] == hashes and manifest["seeds"] == seeds
    assert manifest["descriptor_weight"] == run.DESCRIPTOR_WEIGHT
    assert manifest["shared_runner_sha256"] == run.sha256(Path(origin.__file__))
    assert manifest["runner_sha256"] == run.sha256(Path(run.__file__))
    new = collect_campaigns(tasks, seeds)
    hte_path, ir_path = origin.HTE / "final/task_costs.csv", origin.IR / "final/per_seed_results.csv"
    previous_path = origin.OUTPUT / "final/bodi_campaigns.csv"
    hte = read_csv(hte_path)
    ir = read_csv(ir_path).rename(columns={"restricted_cost": "cost"}).assign(dataset="Ir-Br", protocol="A", task="IR")
    previous = read_csv(previous_path).assign(method=run.ORIGIN_METHOD)
    assert (len(hte), len(ir), len(previous), len(new)) == (12600, 800, 1500, 1500)
    assert len(new) == manifest["planned_campaigns"]
    assert not previous.duplicated(KEYS).any()
    assert set(previous[KEYS[:-2] + ["seed"]].itertuples(index=False, name=None)) == set(
        new[KEYS[:-2] + ["seed"]].itertuples(index=False, name=None)
    )
    columns = [*KEYS, "cost", "success"]
    campaigns = pd.concat([data[columns] for data in (hte, ir, new)], ignore_index=True)
    assert not campaigns.duplicated(KEYS).any() and set(campaigns.method) == set(METHOD_STYLE)
    assert campaigns.loc[~campaigns.success, "cost"].eq(100).all()
    assert set(campaigns.groupby(["dataset", "protocol"]).groups) == set(SETTINGS)

    summary, tests, curves, versus_origin = summarize(campaigns, previous, tasks, seeds)
    verified_tests = verify_baseline_statistics(tests)
    table = markdown_table(summary)
    style()
    REPORT.mkdir(parents=True, exist_ok=True)
    final = run.OUTPUT / "final"
    final.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=final) as directory:
        stage = Path(directory)
        figures = stage / "figures"
        figures.mkdir()
        for protocol in ("A", "B"):
            attainment_figure(curves, protocol, figures)
        difference_figure(tests, figures)
        for name, data in (
            ("bodi_campaigns", new), ("summary", summary), ("paired_significance", tests),
            ("paired_vs_bodi_origin", versus_origin), ("attainment", curves),
        ):
            data.to_csv(stage / f"{name}.csv", index=False)
        (stage / "table1.txt").write_text(table)
        (stage / "validation.json").write_text(json.dumps(dict(
            validated_bodi_campaigns=len(new), report_campaigns=len(campaigns), replay_campaigns=replay["campaigns"],
            seeds_per_task_protocol=len(seeds), eight_tasks=len(tasks), seven_dataset_settings=len(SETTINGS),
            reproduced_baseline_raw_pvalues=verified_tests, report_methods=list(METHOD_STYLE), descriptor_weight=run.DESCRIPTOR_WEIGHT,
            origin_label=run.ORIGIN_METHOD,
            source_sha256={str(path.relative_to(run.REPO)): run.sha256(path) for path in (hte_path, ir_path, previous_path)},
        ), indent=2) + "\n")
        for path in figures.iterdir():
            shutil.copyfile(path, REPORT / path.name)
        for path in stage.iterdir():
            if path.is_file():
                path.replace(final / path.name)
    print(table)
    print(versus_origin[["dataset", "protocol", "mean_bodi", "mean_bodi_origin", "p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
