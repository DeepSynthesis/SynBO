"""Protocol A campaigns on frozen libraries with the production SynBO and SynBO-std models."""
import argparse
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[2] / "optimization" / "runners"
sys.path.insert(0, str(TARGET))
import run_order3_ablation as bench
from finite_std_attainment import propose as propose_std

RESULT = HERE / "results/distance_calibrated"
CASES = ("BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers")


def load_case(case, representation):
    task = bench.load_task(case)
    if case in {"TrpB", "dye_lasers"}:
        starts = {int(seed): values["A"] for seed, values in task["starts"].items()}
    else:
        frame = pd.read_csv((bench.IR_REF if case == "Ir-Br" else bench.CROSS_REF / case) / "candidates.csv")
        ids = pd.Index(frame.candidate_id)
        starts = {int(seed): ids.get_indexer(values["A"]).tolist() for seed, values in task["starts"].items()}

    if representation == "onehot":
        task["arrays"] = [a if case == "CHA" and j < 2 else np.eye(len(a))
                          for j, a in enumerate(task["arrays"])]
    elif representation != "native":
        task["arrays"] = descriptor_tables(case, representation, task)
    if any(len(rows) != 2 or len(set(rows)) != 2 or min(rows) < 0 for rows in starts.values()):
        raise ValueError(f"Invalid frozen starting pair for {case}")
    task["prior_geometry"] = bench.LibraryGeometry.from_codes(task["arrays"], task["codes"])
    return task, starts


def descriptor_tables(case, rep, task):
    if rep == "dft" and (case.startswith("BH") or case in {"Suzuki", "CHA"}):
        return task["arrays"]
    if case == "dye_lasers" and rep == "rdkit":
        meta = json.loads((bench.INPUTS_ROOT / "dye_lasers/design.json").read_text())
        folder = HERE.parents[1].parent / "dye_descriptors/features"
        return [StandardScaler().fit_transform(pd.read_csv(folder / f"{rep}_{f}.csv", index_col="smiles").loc[levels])
                for f, levels in zip(meta["factors"], meta["levels"], strict=True)]
    if not ((case.startswith("BH") and rep in {"mordred", "rdkit"}) or
            (case == "CHA" and rep in {"xtb", "rdkit"})):
        raise ValueError(f"Unknown representation {rep} for {case}")
    ref = bench.CROSS_REF
    spec = json.loads((ref / "config.json").read_text())["tasks"][case]
    frame = pd.read_csv(ref / case / "candidates.csv")
    tables = []
    for j, factor in enumerate(spec["factors"]):
        if case == "CHA" and j < 2:
            tables.append(task["arrays"][j])
            continue
        if rep == "mordred":
            path = bench.INPUTS_ROOT / "bh_mordred" / f"{factor}_shields_mordred.csv.gz"
        else:
            suffix = "RDKit" if rep == "rdkit" else "xtb"
            path = bench.BASE.parent / "datasets" / spec["dataset"] / "descriptors" / f"{factor}_{suffix}.csv"
        levels = sorted(frame[factor].astype(str).unique())
        np.testing.assert_array_equal(np.array(levels)[task["codes"][:, j]], frame[factor].astype(str))
        table = pd.read_csv(path, index_col=0)
        table.index = table.index.astype(str)
        values = table.loc[levels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values).all(axis=0) & (np.ptp(values, axis=0) > 0)
        tables.append(StandardScaler().fit_transform(values[:, valid]))
    return tables


def campaign(task, start, model, seed, device):
    rows = list(start)
    np.random.seed(seed)
    random.seed(seed)
    with TemporaryDirectory() as directory:
        if model == "greedy":
            from greedy import make_greedy
            library = SimpleNamespace(blocks=task["arrays"], codes=task["codes"], y=task["outcomes"],
                                      n=len(task["codes"]), batch_size=2, scaled=True)
            greedy = make_greedy(library, seed, Path(directory))
        while len(rows) < 100 and not task["hit_mask"][rows[-2:]].any():
            torch.manual_seed(seed)
            folder = Path(directory)
            if model == "greedy":
                batch = greedy(rows).tolist()
            elif task["kind"] == "dye":
                gp = "HCGP" if model == "synbo" else "GP"
                batch = bench.propose_dye(task, rows, 2, seed, 2, folder, device, sg_model=gp)
            elif model == "synbo":
                batch = bench.propose_single(task, rows, 2, seed, 2, folder, device)
            else:
                batch = propose_std(task, rows, seed, folder, device, batch_size=2)
            if len(batch) != 2 or len(set(rows + batch)) != len(rows) + 2 or not all(0 <= i < len(task["codes"]) for i in batch):
                raise ValueError(f"Invalid batch {batch} at seed {seed}")
            rows.extend(batch)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("representation", help="onehot, native, or a descriptor family available for this task")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    task, starts = load_case(args.case, args.representation)
    seeds = args.seed or range(1, 51 if args.case.startswith("BH") else 101)
    for seed in seeds:
        for model in ("synbo", "std"):
            rows = campaign(task, starts[seed], model, seed, torch.device(args.device))
            out = RESULT / args.representation / args.case / model / f"{seed:03}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            bench.write_json(out, dict(task=args.case, representation=args.representation, model=model, seed=seed,
                                       rows=rows, cost=len(rows), hit=bool(task["hit_mask"][rows].any())))
