"""CHA replication of the Suzuki chemical-group permutation ablation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "suzuki_doyle"))
from common import Design, EXP, destination
from random_groups import CROSS_REF, Grouping, PARTITIONS, digest, prior_vector, slug
from run_order3_ablation import HCGPSurrogateModel, propose_single
from finite_std_attainment import propose as propose_flat

RESULT = EXP / "comparison_results/cha_random_chemical_groups"
ARCHIVE = CROSS_REF / "reference/inputs/CHA"
DATA = EXP.parent / "datasets/CHA_HTE"
DESCRIPTORS = ("DFT", "RDKit")
ARMS = ("chemical", "flat_GP", *PARTITIONS)


class CHADesign(Design):
    def __init__(self):
        spec = json.loads((CROSS_REF / "reference/config.json").read_text())["tasks"]["CHA"]
        hashes = json.loads((CROSS_REF / "provenance.json").read_text())["reference_file_sha256"]
        for name in ("candidates.csv", "initial_ids.json", "synbo_features.npz"):
            assert digest(ARCHIVE / name) == hashes[f"inputs/CHA/{name}"]
        self.results = RESULT
        self.frame = pd.read_csv(ARCHIVE / "candidates.csv", float_precision="round_trip")
        raw = pd.read_csv(DATA / "CHA_HTE.csv", float_precision="round_trip").rename(columns={"index":"candidate_id"})
        pd.testing.assert_frame_equal(self.frame, raw[self.frame.columns], check_exact=True)
        self.factors = spec["factors"]
        assert self.factors == ["concentration", "temperature", "base", "ligand", "solvent"]
        self.ids = self.frame.candidate_id.to_numpy()
        self.positions = {cid: i for i, cid in enumerate(self.ids)}
        self.y = self.frame[spec["target"]].to_numpy()
        assert self.frame[self.factors].drop_duplicates().shape[0] == len(self.positions) == 1728
        assert np.isfinite(self.y).all() and (self.y >= spec["threshold"]).sum() == 9
        assert np.quantile(self.y, .995) == spec["threshold"]
        starts = json.loads((ARCHIVE / "initial_ids.json").read_text())
        self.meta = dict(threshold=spec["threshold"], protocols={"A":2,"B":5}, budget=100, starts=starts)
        for seed in range(1, 101):
            expected = np.random.default_rng(seed).permutation(self.ids)
            for p, q in self.meta["protocols"].items():
                assert starts[str(seed)][p] == expected[:q].tolist()
        levels = [pd.Index(sorted(self.frame[f].unique())) for f in self.factors]
        self.codes = np.column_stack([v.get_indexer(self.frame[f]) for f,v in zip(self.factors, levels)])
        with np.load(ARCHIVE / "synbo_features.npz") as z:
            frozen = np.split(z["x"], np.cumsum(z["dims"])[:-1], axis=1)
        dft, rdkit = [], []
        self.omitted = {}
        for j, (factor, names, block) in enumerate(zip(self.factors, levels, frozen)):
            code = self.codes[:,j]
            _, first = np.unique(code, return_index=True)
            table = block[first].copy()
            np.testing.assert_array_equal(table[code], block)
            dft.append(table)
            if j < 2:
                rdkit.append(table)
                continue
            raw_table = pd.read_csv(DATA / "descriptors" / f"{factor}_RDKit.csv", index_col=0)
            assert raw_table.index.is_unique and set(names) == set(raw_table.index)
            empty = raw_table.isna().all()
            self.omitted[factor] = raw_table.columns[empty].tolist()
            values = raw_table.loc[names, ~empty].to_numpy(dtype=float)
            assert np.isfinite(values).all() and len(np.unique(values, axis=0)) == len(names)
            rdkit.append(StandardScaler().fit_transform(values))
        self.inputs = {"DFT":dft, "RDKit":rdkit}
        assert [b.shape[1] for b in dft] == spec["synbo_dims"]
        assert [b.shape[1] for b in rdkit] == [1,1,209,217,217]


def setup():
    global design, tasks
    torch.set_num_threads(1)
    design = CHADesign()
    tasks = {}
    files = [ARCHIVE / a for a in ("candidates.csv","initial_ids.json","synbo_features.npz")]
    files += [DATA / "CHA_HTE.csv", *(DATA / "descriptors").glob("*_RDKit.csv")]
    manifest = dict(seeds=list(range(1,101)), partitions=PARTITIONS, protocols=design.meta["protocols"],
                    budget=100, threshold=design.meta["threshold"], n_conditions=1728, n_qualifying=9,
                    source_factors=design.factors, fixed_blocks=["concentration","temperature"],
                    feature_scaling="Archived DFT Z-scores. RDKit Z-scores over reagent levels, ddof=0.",
                    omitted_all_missing_rdkit_columns=design.omitted,
                    input_sha256={str(f.relative_to(EXP)):digest(f) for f in files},
                    contrast="(shuffled - chemical on RDKit) minus (shuffled - chemical on DFT)",
                    interpretation="Positive contrast favors greater buffering on RDKit. Assess representation difficulty independently of the shuffled HCGP via flat-GP cost.",
                    settings="Order-2 HCGP, warm starts; each coordinate keeps its initial lengthscale and Gamma prior; qLogEI with 128 Sobol draws; full finite pool.",
                    partitions_by_descriptor={})
    for desc, arrays in design.inputs.items():
        dims = [a.shape[1] for a in arrays]
        n = sum(dims)
        source = np.repeat(np.arange(5),dims)
        tasks[desc, "flat_GP"] = dict(codes=design.codes, arrays=arrays, outcomes=design.y[:,None])
        mix = {}
        for layout in ("chemical", *PARTITIONS):
            perm = np.arange(n)
            if layout != "chemical":
                perm[2:] = np.random.default_rng(layout).permutation(perm[2:])
            group = Grouping(arrays, design.codes, design.y, perm)
            tasks[desc, layout] = group.task
            if layout == "chemical":
                continue
            counts = [np.bincount(v, minlength=5).tolist() for v in np.split(source[perm], np.cumsum(dims)[:-1])]
            assert counts[:2] == [[1,0,0,0,0],[0,1,0,0,0]]
            assert all(np.count_nonzero(row) == 3 for row in counts[2:])
            settings = dict(device=torch.device("cpu"), num_dims=n, descriptor_dims=dims, max_order=2)
            original_model = HCGPSurrogateModel(**settings)
            shuffled_model = group.task["surrogate_factory"](**settings)
            original_model._geometry = shuffled_model._geometry = group.task["prior_geometry"]
            orig = original_model._build_covar_module().base_kernel
            shuffled = shuffled_model._build_covar_module().base_kernel
            for attr in ("initial_length","rate","concentration"):
                torch.testing.assert_close(prior_vector(orig,attr)[perm],prior_vector(shuffled,attr),atol=0,rtol=0)
            mix[layout] = dict(permutation=perm.tolist(),source_counts_by_block=counts)
        manifest["partitions_by_descriptor"][desc] = dict(widths=dims, layouts=mix)
    RESULT.mkdir(parents=True, exist_ok=True)
    path = RESULT / "design.json"
    contents = json.dumps(manifest, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == contents
    else:
        path.write_text(contents)


def run_job(job):
    desc, arm, proto, seed = job
    selected = design.starts(proto, seed)
    q = design.meta["protocols"][proto]
    cpu = torch.device("cpu")
    task = tasks[desc, arm]
    random.seed(seed)
    np.random.seed(seed)
    started = time.monotonic()
    with TemporaryDirectory(prefix="cha-chemical-groups-") as work:
        while len(selected) < 100 and design.y[selected].max() < design.meta["threshold"]:
            torch.manual_seed(seed)
            if arm == "flat_GP":
                chosen = propose_flat(task, selected, seed, Path(work), cpu, batch_size=q)
            else:
                chosen = propose_single(task, selected, q, seed, 2, Path(work), cpu)
            assert len(chosen) == q and len(set(selected + chosen)) == len(selected) + q
            selected.extend(chosen)
    design.save(slug(desc, arm), proto, seed, selected, time.monotonic() - started)
    return job


def main():
    setup()
    jobs = [(desc, arm, p, s) for s in range(1,101) for arm in ARMS for p in ("A","B")
            for desc in DESCRIPTORS if not destination(slug(desc,arm),p,s,RESULT).exists()]
    workers = min(int(os.environ.get("CHA_GROUP_WORKERS","60")), len(os.sched_getaffinity(0)))
    failed = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(run_job,job):job for job in jobs}
        for n, fut in enumerate(as_completed(futures),1):
            try:
                fut.result()
            except Exception as exc:
                failed.append(futures[fut])
                print("Failed",futures[fut],repr(exc),flush=True)
            if n % 100 == 0 or n == len(jobs):
                print(n,"/",len(jobs),"finished;",len(failed),"failed",flush=True)
    if failed:
        raise RuntimeError(f"Incomplete trajectories: {failed}")


if __name__ == "__main__":
    main()
