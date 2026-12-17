"""Audit the completed study and summarize the prespecified paired contrasts."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import locality
import replay_study as study
from significance import signed_rank_exact

OUT = study.RESULT
GROUPS = {
    "matched_factorial": {
        "matched_chem": {"flat_chem":1, "full":-1},
        "matched_onehot": {"flat_onehot":1, "hc_onehot":-1},
        "matched_interaction": {"flat_chem":1, "full":-1, "flat_onehot":-1, "hc_onehot":1},
    },
    "native_factorial": {
        "standard_chem": {"standard_chem":1, "full":-1},
        "standard_onehot": {"standard_onehot":1, "hc_onehot":-1},
        "standard_interaction": {"standard_chem":1, "full":-1, "standard_onehot":-1, "hc_onehot":1},
    },
    "components": {
        "remove_pairs": {"main_only":1, "full":-1},
        "fix_order_mass": {"fixed_order_mass":1, "full":-1},
        "remove_order_bound": {"free_mass":1, "bounded_mass":-1},
        "block_scale": {"block_scale":1, "full":-1},
    },
    "lengthscales": {"fixed_scale": {"fixed_lengthscales":1,"full":-1}},
    "Suzuki_descriptors": {arm: {arm:1, "full":-1} for arm in ("rdkit","hc_onehot","ligand_qspoc","qspoc")},
}


def dataset(case):
    return "B–H" if case.startswith("BH") else case


def camp_ledger():
    records, manifest = [], {}
    for case in study.CASES:
        task = study.inputs(case)
        study.TASKS[case] = task
        if case=="Suzuki":
            study.add_suzuki_descriptors(task)
        native = task["chem"]
        digest = hashlib.sha256()
        for arr in (task["ids"], native["codes"], native["outcomes"], native["hit_mask"],
                    *(task["starts"][s] for s in study.seeds_for(case))):
            digest.update(np.ascontiguousarray(arr).tobytes())
        representations = {arm:[hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                                for a in task[arm]["arrays"]] for arm in ("chem","onehot",*(study.DESCRIPTORS if case=="Suzuki" else ()))}
        manifest[case] = dict(candidate_ids_codes_outcomes_hits_starts_sha256=digest.hexdigest(),
                              representation_hashes=representations, rows=len(task["ids"]), targets=int(native["hit_mask"].sum()),
                              threshold=native["threshold"],
                              seeds=list(study.seeds_for(case)), arms=list(study.arms_for(case)))
        for arm in study.arms_for(case):
            for seed in study.seeds_for(case):
                path = study.CACHE / case / arm / f"{seed:03}.json"
                row = json.loads(path.read_text())
                assert (row["dataset"],row["arm"],row["seed"]) == (case,arm,seed)
                success = study.check_trace(case, seed, row["rows"])
                assert success == row["success"] and len(row["rows"]) == row["cost"]
                np.testing.assert_array_equal(task["ids"][row["rows"]],row["candidate_ids"])
                assert row["fits"] == (row["cost"]//2-1)*native["outcomes"].shape[1]
                first = np.flatnonzero(native["hit_mask"][row["rows"]])
                records.append(dict(dataset=dataset(case), task=case, seed=seed, arm=arm, cost=row["cost"],
                                    success=success, first_hit_position=(int(first[0])+1 if len(first) else None),
                                    candidate_ids=json.dumps(row["candidate_ids"],separators=(",",":"))))
    return pd.DataFrame(records), manifest


def effect_results(ledger):
    means, effects = [], []
    for ds, rows in ledger.groupby("dataset"):
        wide = rows.pivot(index=["seed","task"],columns="arm",values="cost")
        assert wide.notna().all().all()
        byseed = wide.groupby(level="seed").sum()
        nsub = rows.task.nunique()
        assert len(byseed)*nsub == len(wide)
        for arm in wide:
            run = rows[rows.arm==arm]
            means.append(dict(dataset=ds,arm=arm,seeds=len(byseed),trajectories=len(run),
                              mean_capped=run.cost.mean(),hits=int(run.success.sum()),hits_at_100=int((run.success & run.cost.eq(100)).sum())))
        for family, contrasts in GROUPS.items():
            for key, weights in contrasts.items():
                if not set(weights).issubset(wide.columns):
                    continue
                total = sum(weight*byseed[arm] for arm,weight in weights.items()).to_numpy()
                delta = total/nsub
                effects.append(dict(dataset=ds,family=family,contrast=key,seeds=len(delta),delta=delta.mean(),
                                    positive=int((total>0).sum()),zero=int((total==0).sum()),negative=int((total<0).sum()),
                                    p_raw=signed_rank_exact(total)["p_raw"]))
    effects = pd.DataFrame(effects)
    return pd.DataFrame(means), effects


def locality_results():
    frames = []
    for case in study.CASES:
        n_obj = study.TASKS[case]["chem"]["outcomes"].shape[1]
        orders = [o for o in locality.ORDERS if o<=len(study.TASKS[case]["chem"]["arrays"])]
        expected = pd.MultiIndex.from_product([locality.SIZES,orders,range(n_obj)], names=["n","order","objective"])
        for s in range(1,locality.REPEATS+1):
            rows = pd.read_csv(locality.ROOT/case/f"{s:03}.csv")
            assert rows.task.eq(case).all() and rows.split.eq(s).all() and rows.r.between(-1,1).all()
            assert rows.set_index(["n","order","objective"]).index.equals(expected)
            frames.append(rows)
    data = pd.concat(frames,ignore_index=True)
    data["dataset"] = data.task.map(dataset)
    # Give the five B–H subtasks equal weight within each split.
    wide = data.groupby(["dataset","split","n","order"]).r.mean().unstack("order")
    stats = []
    for (ds,n), group in wide.groupby(["dataset","n"]):
        for order in locality.ORDERS:
            vals = group[order].dropna()
            if vals.empty:
                continue
            assert len(vals)==locality.REPEATS
            diff = (vals-group.loc[vals.index,0]).to_numpy()
            stats.append(dict(dataset=ds,n=n,order=order,splits=len(vals),r=vals.mean(),
                              delta_vs_flat=diff.mean()))
    return data,pd.DataFrame(stats)


def archive_check(ledger):
    out = []
    ref = pd.read_csv(study.bench.CROSS_REF/"final/task_costs.csv").query("protocol=='A'").copy()
    ref["arm"] = ref.method.map({"synbo":"full","std":"standard_chem","SynBO":"full","SynBO (std)":"standard_chem"})
    merged = ledger[ledger.arm.isin(["full","standard_chem"])].merge(ref[ref.arm.notna()],on=["task","seed","arm"],
                     validate="one_to_one",suffixes=("","_archive"))
    assert len(merged)==len(ledger[ledger.arm.isin(["full","standard_chem"])])
    for (ds,arm), g in merged.groupby(["dataset","arm"]):
        out.append(dict(dataset=ds,arm=arm,trajectories=len(g),new_mean=g.cost.mean(),archived_mean=g.cost_archive.mean(),
                        changed_counts=int(g.cost.ne(g.cost_archive).sum()),changed_hits=int(g.success.ne(g.success_archive).sum())))
    return pd.DataFrame(out)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    ledger, manifest = camp_ledger()
    means, effects = effect_results(ledger)
    splits, loc = locality_results()
    for name, table in [("campaigns.csv.gz",ledger),("summary.csv",means),("paired_effects.csv",effects),
                        ("locality_splits.csv.gz",splits),("locality.csv",loc),("archive_check.csv",archive_check(ledger))]:
        table.to_csv(OUT/name,index=False,float_format="%.12g",
                     compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)
    sources = [Path(__file__),Path(study.__file__),Path(locality.__file__),Path(study.controls.__file__),
               Path(study.original.__file__),Path(study.bench.__file__),
               *(study.original.ROOT/"src/synbo/algorithm"/s for s in ("sg_model.py","bo_core.py","acq_function.py","hc_kernel.py"))]
    study.bench.write_json(OUT/"protocol.json",dict(tasks=manifest, campaigns=len(ledger), contrasts=GROUPS, budget=100, q=2,
        stopping="Complete first successful batch including initialization. Budget misses cost 100. Hits at 100 count as successes.",
        factorial="Native standard GP and flat GP with HCGP-matched coordinate priors and warm starts, each on original and one-hot blocks.",
        inference="Equal-weight tasks within B-H seed. Contrasts pair capped counts at the same start.",
        locality=dict(training_sizes=locality.SIZES,pairs=locality.PAIRS,splits=locality.REPEATS,
                      metric="Pearson correlation of normalized fitted-kernel similarity with negative absolute response difference on held-out pairs; per objective and subtask before within-split averaging."),
        source_sha256={str(p.relative_to(study.original.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        execution="CPU double precision, one BLAS and Torch thread per worker; complete full-pool discrete qLogEI with 128 Sobol draws.",
        packages={k:version(k) for k in ("torch","numpy","botorch","gpytorch","scipy","pandas")}))


if __name__ == "__main__":
    main()
