"""Run paired Suzuki campaigns with the original native benchmark policies."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import multiprocessing
import os
import random
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path

from common import Design, EXP, HERE, OUT, destination, jobs
import numpy as np
import pandas as pd

TARGET = HERE.parent
REF = TARGET / "library_comparison/reference"
sys.path[:0] = [str(EXP.parents[1]), str(TARGET), str(REF)]
for name in ("gryffin", "greedy", "dragonfly"):
    sys.path.insert(0, str(EXP / "baselines" / name))


def init(method, results=OUT):
    global d, torch
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    d = Design(results)
    if method == "gryffin":
        import gryffin_numerics, gryffin_exact_memo, gryffin_categorical

        gryffin_numerics.install()
        gryffin_exact_memo.install()
        library = os.environ.get("GRYFFIN_DENSITY_LIB")
        if library:
            gryffin_categorical.install(library)


def bodi(p, s):
    import run_bodi as origin
    from run_bodi_descriptors import distance_tables, descriptor_embedding

    categories = [pd.factorize(d.frame[f]) for f in d.factors]
    levels = tuple(tuple(labels) for _, labels in categories)
    tables, _ = distance_tables(
        [d.tables[f].loc[list(labels)].to_numpy() for f, labels in zip(d.factors, levels)], 0.5
    )
    task = origin.Task(
        "Suzuki",
        "mp_yield",
        tuple(d.factors),
        levels,
        d.meta["threshold"],
        0.995,
        {s: {p: d.starts(p, s)}},
        {p: (d.meta["protocols"][p],) * 2},
        100,
        d.ids,
        d.y,
        torch.as_tensor(np.column_stack([c for c, _ in categories]), dtype=torch.double),
    )
    trace, _ = origin.run_campaign(
        task, p, s, embedding=partial(descriptor_embedding, distances=tables), method="BODi"
    )
    return [d.positions[i] for i in trace.candidate_id]


def gryffin(q, s):
    from gryffin_core import DatasetConfig, build_category_descriptors, create_gryffin_config
    from gryffin_worker import FiniteTableMapper
    from gryffin import Gryffin

    frame = d.frame[["index"] + d.factors]
    spec = dict(factors=d.factors, gryffin_descriptors={f: "dft" for f in d.factors})
    cats = build_category_descriptors(d.tables, d.factors, n_components=50)
    cfg = DatasetConfig(
        dataset="Suzuki",
        desc_columns=d.factors,
        desc_suffix=["dft"] * 5,
        objectives=["mp_yield"],
        objective_modes=["max"],
        budget=100,
        batch_size=q,
    )
    config = create_gryffin_config(frame, cats, cfg, random_seed=s)
    config["general"]["num_cpus"] = 1
    mapper = FiniteTableMapper(frame, spec)
    optimizer = Gryffin(config_dict=config)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)

    def ask(rows):
        obs = [dict(mapper.parameters[i], mp_yield=float(d.y[i])) for i in rows]
        for attempt in range(3):
            try:
                proposals = optimizer.recommend(observations=obs)
                used = set(d.ids[rows])
                batch = []
                for j, proposal in enumerate(proposals):
                    cid, _, _ = mapper.choose(proposal, used, optimizer, j)
                    used.add(cid)
                    batch.append(d.positions[cid])
                return batch
            except ValueError as exc:
                if "Non-finite Gryffin acquisition value" not in str(exc) or attempt == 2:
                    raise

    return ask


def campaign(method, p, s, folder):
    rows = d.starts(p, s)
    q = d.meta["protocols"][p]
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if method == "bodi":
        return bodi(p, s)
    if method == "dragonfly":
        from dragonfly_finite import FiniteCandidateGPBandit
        from sklearn.preprocessing import MinMaxScaler

        opt = FiniteCandidateGPBandit(np.clip(MinMaxScaler().fit_transform(d.x), 0, 1), d.ids.tolist())
    elif method == "gryffin":
        ask = gryffin(q, s)
    elif method == "ofat":
        from batched_ofat import BatchedOFAT

        opt = BatchedOFAT(d.frame[d.factors].to_numpy().tolist(), s, rows, d.y[rows])
    elif method == "greedy":
        from greedy_benchmark import select_predicted_best

        frame = pd.DataFrame(d.x)
    elif method == "edbo":
        from benchmark.optimization.baselines.edboplus.edbo.plus.optimizer_botorch import (
            EDBOplus,
        )
        from benchmark.optimization.baselines.edboplus.edbo.plus.utils import EDBOStandardScaler
        from sklearn.preprocessing import MinMaxScaler

        features = ["f%d" % j for j in range(d.x.shape[1])]
        scope = pd.DataFrame(d.x, columns=features)
        scope.insert(0, "index", d.ids)
        scope["outcome"] = "PENDING"
        scope["priority"] = 0
    elif method in {"synbo", "std"}:
        from sklearn.preprocessing import StandardScaler
        from run_order3_ablation import propose_single
        from finite_std_attainment import propose as propose_std

        arrays = [StandardScaler().fit_transform(block) for block in d.arrays]
        task = dict(codes=d.codes, arrays=arrays, outcomes=d.y[:, None])
    while len(rows) < 100 and d.y[rows].max() < d.meta["threshold"]:
        remaining = np.setdiff1d(np.arange(len(d.ids)), rows)
        if method == "random":
            chosen = np.random.choice(remaining, q, replace=False).tolist()
        elif method == "ofat":
            observed = {i: float(d.y[i]) for i in rows}
            if len(rows) > q:
                opt.tell(observed)
            chosen = opt.ask(q, observed)
        elif method == "greedy":
            observed = pd.DataFrame({"outcome": d.y[rows]}, index=rows)
            chosen = select_predicted_best(
                frame, observed, remaining.tolist(), ["max"], q, s * 10000 + len(rows), model_n_jobs=1
            )
        elif method == "dragonfly":
            opt.tell_indices([(int(d.ids[i]), float(d.y[i])) for i in rows[-q:]])
            chosen = [d.positions[opt.ask_index()] for _ in range(q)]
        elif method == "gryffin":
            chosen = ask(rows)
        elif method == "edbo":
            for i in rows[-q:]:
                scope.loc[scope["index"] == d.ids[i], "outcome"] = str(float(d.y[i]))
            scope.to_csv(folder / "reaction.csv", index=False)
            scope = EDBOplus().run(
                objectives=["outcome"],
                objective_mode=["max"],
                objective_thresholds=[None],
                directory=str(folder),
                filename="reaction.csv",
                columns_features=features.copy(),
                batch=q,
                init_sampling_method="with_index",
                seed=s,
                scaler_features=MinMaxScaler(),
                scaler_objectives=EDBOStandardScaler(),
                acquisition_function="EHVI",
                acquisition_function_sampler="SobolQMCNormalSampler",
            )
            chosen = [d.positions[int(i)] for i in scope.loc[scope.priority >= 0.5, "index"]]
        elif method == "synbo":
            torch.manual_seed(s)
            chosen = propose_single(task, rows, q, s, 2, folder, torch.device("cpu"))
        elif method == "std":
            torch.manual_seed(s)
            chosen = propose_std(task, rows, s, folder, torch.device("cpu"), batch_size=q)
        else:
            raise ValueError(method)
        assert len(chosen) == q and len(set(chosen)) == q and not set(chosen).intersection(rows)
        rows.extend(chosen)
        if method in ("edbo", "gryffin", "dragonfly"):
            progress = folder / "progress"
            progress.write_text("%s %d %d\n" % (p, s, len(rows)))
    return rows


def run(item):
    method, p, s = item
    import contextlib

    if destination(method, p, s, d.results).exists():
        return method, p, s, "already completed"
    started = time.monotonic()
    with TemporaryDirectory(prefix="suzuki4608-%s-%s-%03d-" % (method, p, s)) as tmp, open(
        os.devnull, "w"
    ) as quiet:
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            rows = campaign(method, p, s, Path(tmp))
        d.save(method, p, s, rows, time.monotonic() - started)
    return (method, p, s, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "method",
        choices=["synbo", "std", "bodi", "edbo", "dragonfly", "greedy", "random", "ofat", "gryffin"],
    )
    parser.add_argument("workers", type=int)
    parser.add_argument("--seeds", type=int, nargs=2, metavar=("FIRST", "LAST"), default=(1, 100))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--protocol", choices=("A", "B"))
    args = parser.parse_args()
    work = [
        (args.method, p, s)
        for p, s in jobs(args.method)
        if args.seeds[0] <= s <= args.seeds[1] and (args.protocol is None or p == args.protocol)
    ]
    if args.reverse:
        work.reverse()
    failed = []
    with ProcessPoolExecutor(
        args.workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=init,
        initargs=(args.method,),
    ) as pool:
        futures = [pool.submit(run, w) for w in work]
        for future in as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception:
                import traceback

                traceback.print_exc()
                failed.append(work[futures.index(future)])
    if failed:
        raise SystemExit("Failed campaigns: %r" % failed)
