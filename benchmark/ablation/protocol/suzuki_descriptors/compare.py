"""Replay two additional Suzuki representations under the published HCGP protocol."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ablation_controls"))
import replay as controls
from significance import holm, signed_rank_exact

NEW = ("qspoc", "ligand_qspoc")
BASELINES = ("full", "hc_onehot")
CONTRASTS = [(a, b) for a in NEW for b in BASELINES]
TASKS = {}


def prepare():
    info, _ = controls.prepare("Suzuki")
    originals = controls.TASKS["Suzuki"]
    task = originals["chem"]
    root = controls.original.EXP.parent / "datasets/suzuki_HTE"
    raw = pd.read_csv(root / "suzuki_HTE.csv").set_index("index").loc[task["candidate_ids"]]
    levels = {}
    tables = []
    rdkit = []
    hashes = {}
    for i, factor in enumerate(info["factors"]):
        names = sorted(raw[factor].unique())
        levels[factor] = names
        np.testing.assert_array_equal(raw[factor], np.asarray(names)[task["codes"][:, i]])
        for rep in ("RDKit", "qspoc"):
            path = root / "descriptors" / f"{factor}_{rep}.csv"
            frame = pd.read_csv(path, index_col="name")
            if not frame.index.is_unique or set(names) != set(frame.index):
                raise ValueError(f"Inconsistent {rep} candidate names for {factor}")
            scaled = StandardScaler().fit_transform(frame.loc[names])
            if not np.isfinite(scaled).all():
                raise ValueError(f"Nonfinite {rep} input in {factor}")
            hashes[str(path.relative_to(controls.original.ROOT))] = controls.digest(path)
            if rep == "RDKit":
                rdkit.append(scaled)
            else:
                tables.append(scaled)
    mix = [tables[i] if f == "ligand" else originals["onehot"]["arrays"][i]
           for i, f in enumerate(info["factors"])]
    for arm, arrays in (("rdkit", rdkit), ("qspoc", tables), ("ligand_qspoc", mix)):
        TASKS[arm] = {**task, "arrays": arrays}
    return info, levels, hashes


def run_new(job):
    seed, arm = job
    with patch.dict(controls.TASKS["Suzuki"], {"chem": TASKS[arm]}):
        frame, retries = controls.campaign(("Suzuki", seed, "full"))
    return frame.assign(arm=arm), retries


def main():
    torch.set_num_threads(1)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    info, levels, hashes = prepare()
    ref_dir = controls.OUT
    archive = json.loads((ref_dir / "protocol.json").read_text())
    baseline_path = ref_dir / "trajectories.csv.gz"
    if controls.digest(baseline_path) != archive["trace_sha256"]:
        raise ValueError("Archived baseline trajectories changed")
    for file, expected in archive["source_sha256"].items():
        if controls.digest(controls.original.ROOT / file) != expected:
            raise ValueError(f"Archived source or input changed: {file}")
    old = pd.read_csv(baseline_path, float_precision="round_trip")
    frames = [old[(old.dataset == "Suzuki") & old.arm.isin(BASELINES)]]
    jobs = [(s, arm) for s in controls.original.SEEDS for arm in NEW]
    workers = min(20, len(os.sched_getaffinity(0)))
    meta = dict(dataset=info, levels=levels, models=list(BASELINES + NEW),
                dimensions={k:[a.shape[1] for a in t["arrays"]] for k,t in TASKS.items()},
                design="Native order-2 ARD HCGP; Protocol A seeds 1..50, 2 initial, q=2, 100 capped; >=96.8",
                feature_scaling="Min-max over reagent levels. Use the supplied pre-scaling zero rows for absent ligand/base.",
                contrasts=CONTRASTS, inference="Seed-paired percentile bootstrap, 20000 draws with seed 20261123; exact two-sided Pratt signed-rank, Holm over four new comparisons",
                descriptor_sha256=hashes, baseline_trace_sha256=archive["trace_sha256"],
                control_protocol_sha256=controls.digest(ref_dir / "protocol.json"), script_sha256=controls.digest(Path(__file__)))
    controls.bench.write_json(out / "protocol.json", meta)
    retries = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        for k, (frame, n) in enumerate(pool.map(run_new, jobs), 1):
            frames.append(frame)
            retries += n
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} new campaigns", flush=True)
    trace = pd.concat(frames, ignore_index=True).sort_values(["arm","seed","position"])
    task = TASKS["qspoc"]
    y = pd.Series(task["outcomes"][:,0], index=task["candidate_ids"])
    rows = []
    grouped = trace.groupby(["arm","seed"])
    assert set(grouped.groups) == {(arm,s) for arm in BASELINES + NEW for s in controls.original.SEEDS}
    for (arm, seed), g in grouped:
        ids = g.candidate_id.to_numpy()
        np.testing.assert_array_equal(ids[:2],task["candidate_ids"][task["starts"][seed]])
        n = len(ids)
        assert 2 <= n <= 100 and n % 2 == 0 and len(set(ids)) == n
        np.testing.assert_array_equal(g.position,np.arange(1,n+1))
        np.testing.assert_array_equal(g.batch,np.arange(n)//2)
        observed = y.loc[ids].to_numpy()
        np.testing.assert_allclose(g.yield_pct,observed,atol=1e-12,rtol=0.)
        hits = np.flatnonzero((observed >= info["threshold"]).reshape(-1,2).any(axis=1))
        assert (len(hits) == 1 and 2*(hits[0]+1) == n) or (not len(hits) and n == 100)
        rows.append(dict(arm=arm,seed=seed,capped_experiments=n,success_within_100=bool(len(hits))))
    campaigns = pd.DataFrame(rows)
    summary = campaigns.groupby("arm").agg(mean=("capped_experiments","mean"), median=("capped_experiments","median"),
                                           successes=("success_within_100","sum"), seeds=("seed","size"))
    wide = campaigns.pivot(index="seed",columns="arm",values="capped_experiments")
    samples = np.random.default_rng(20261123).integers(0,50,size=(20000,50))
    effects=[]
    for arm, ref in CONTRASTS:
        delta = (wide[arm] - wide[ref]).to_numpy()
        ci = np.quantile(delta[samples].mean(axis=1),[.025,.975])
        effects.append(dict(arm=arm,reference=ref,mean_difference=delta.mean(),ci_low=ci[0],ci_high=ci[1],
                            p_raw=signed_rank_exact(delta)["p_raw"]))
    effects = pd.DataFrame(effects)
    effects["p_holm"] = holm(effects.p_raw)
    trace.to_csv(out/"trajectories.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    campaigns.to_csv(out/"campaigns.csv",index=False)
    effects.to_csv(out/"paired_effects.csv",index=False)
    summary.to_csv(out/"summary.csv")
    meta.update(extended_fit_retries=retries,trace_sha256=controls.digest(out/"trajectories.csv.gz"))
    controls.bench.write_json(out / "protocol.json", meta)
    print(summary, effects, sep="\n")


if __name__ == "__main__":
    main()
