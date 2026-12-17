"""Paired batch-size sensitivity study: q=1 (1 start) and q=5 (5 starts) vs locked q=2 (2 starts).

Evaluates SynBO (HCGP order-2), SynBO-std (matched flat ARD GP), descriptor-weighted BODi,
and Random across all six locked main-benchmark datasets (B-H: 50 seeds x 5 tasks = 250;
Suzuki, CHA, Ir-Br, TrpB, dye_lasers: 100 seeds each; 750 trajectories per method & protocol),
under a 100-experiment budget with strictly nested starting designs (q1 = q2[:1], q5[:2] = q2).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RESULTS_ROOT = BASE / "results" / "batch_size_study"
MAIN_RESULTS = BASE / "results" / "main"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "library_comparison"))

CASES = [
    ("BH1", "B-H", 50),
    ("BH2", "B-H", 50),
    ("BH3", "B-H", 50),
    ("BH4", "B-H", 50),
    ("BH5", "B-H", 50),
    ("Suzuki", "Suzuki", 100),
    ("CHA", "CHA", 100),
    ("Ir-Br", "Ir-Br", 100),
    ("TrpB", "TrpB", 100),
    ("dye_lasers", "dye_lasers", 100),
]
DATASET_ORDER = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
ALL_METHODS = ["SynBO", "SynBO-std", "BODi", "Random"]
PROTOCOL_Q = {"q1": 1, "q5": 5}
BUDGET = 100


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, suffix=".tmp") as fh:
        tmp = Path(fh.name)
        try:
            json.dump(obj, fh, indent=2, allow_nan=False)
            fh.write("\n")
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load_task_nested(case_name: str) -> dict:
    """Load locked task with 0-based row positions and strictly nested q1/q2/q5 starts."""
    from run_order3_ablation import load_task, CROSS_REF, IR_REF

    task = load_task(case_name)
    n_rows = len(task["codes"])

    if case_name in ("BH1", "BH2", "BH3", "BH4", "BH5", "Suzuki", "CHA"):
        cand = pd.read_csv(CROSS_REF / case_name / "candidates.csv")
        pos_map = {int(cid): idx for idx, cid in enumerate(cand["candidate_id"].tolist())}
        nested = {}
        for s_str, entry in task["starts"].items():
            a_pos = [pos_map[int(cid)] for cid in entry["A"]]
            b_pos = [pos_map[int(cid)] for cid in entry["B"]]
            assert len(a_pos) == 2 and len(b_pos) == 5 and b_pos[:2] == a_pos
            assert len(set(b_pos)) == 5
            nested[s_str] = {"q1": a_pos[:1], "q2": a_pos, "q5": b_pos}
        task["starts"] = nested
        task["score"] = task["outcomes"][:, 0].copy()
    elif case_name == "Ir-Br":
        cand = pd.read_csv(IR_REF / "candidates.csv")
        pos_map = {int(cid): idx for idx, cid in enumerate(cand["candidate_id"].tolist())}
        nested = {}
        all_idx = np.arange(n_rows, dtype=np.int64)
        for s_str, entry in task["starts"].items():
            seed = int(s_str)
            a_pos = [pos_map[int(cid)] for cid in entry["A"]]
            assert len(a_pos) == 2 and len(set(a_pos)) == 2
            avail = np.setdiff1d(all_idx, a_pos)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
            extra = rng.choice(avail, size=3, replace=False).tolist()
            b_pos = a_pos + [int(i) for i in extra]
            assert len(b_pos) == 5 and len(set(b_pos)) == 5 and b_pos[:2] == a_pos
            nested[s_str] = {"q1": a_pos[:1], "q2": a_pos, "q5": b_pos}
        task["starts"] = nested
        task["score"] = task["outcomes"][:, 0].copy()
    elif case_name in ("TrpB", "dye_lasers"):
        nested = {}
        for s_str, entry in task["starts"].items():
            a_pos = [int(i) for i in entry["A"]]
            b_pos = [int(i) for i in entry["B"]]
            assert len(a_pos) == 2 and len(b_pos) == 5 and b_pos[:2] == a_pos
            assert len(set(b_pos)) == 5
            nested[s_str] = {"q1": a_pos[:1], "q2": a_pos, "q5": b_pos}
        task["starts"] = nested
        if case_name == "dye_lasers":
            peak, overlap, rate = task["outcomes"].T
            task["score"] = peak * (1.0 - overlap) * ((rate + 0.01) / 2.01)
        else:
            task["score"] = task["outcomes"][:, 0].copy()
    else:
        raise ValueError(f"Unknown case: {case_name}")

    return task


def run_random_all(protocols: list[str], cases: list[tuple[str, str, int]], out_root: Path) -> None:
    for case_name, dataset, n_seeds in cases:
        task = load_task_nested(case_name)
        n_rows = len(task["codes"])
        hit_mask = task["hit_mask"]
        all_idx = np.arange(n_rows, dtype=np.int64)
        for proto in protocols:
            q = PROTOCOL_Q[proto]
            for seed in range(1, n_seeds + 1):
                dest = out_root / "runs" / proto / case_name / "Random" / f"{seed:03d}.json"
                if dest.exists():
                    continue
                ids = list(task["starts"][str(seed)][proto])
                rng = np.random.default_rng(seed * 1000 + q)
                avail = np.setdiff1d(all_idx, ids)
                perm = rng.permutation(avail).tolist()
                cursor = 0
                while not hit_mask[ids].any() and len(ids) < BUDGET:
                    ids.extend(perm[cursor : cursor + q])
                    cursor += q
                hit = bool(hit_mask[ids[:BUDGET]].any())
                capped = min(len(ids), BUDGET)
                write_json_atomic(
                    dest,
                    {
                        "protocol": proto,
                        "q": q,
                        "dataset": dataset,
                        "task": case_name,
                        "method": "Random",
                        "seed": seed,
                        "capped_experiments": int(capped),
                        "hit": hit,
                        "ids": [int(i) for i in ids[:BUDGET]],
                        "elapsed_seconds": 0.0,
                    },
                )


# Worker-local state for GPU BO methods
_DEVICE = None
_TASK_CACHE: dict[str, dict] = {}
_BODI_CACHE: dict[str, tuple] = {}


def _init_gpu_worker(gpu_id: int) -> None:
    global _DEVICE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore")
    _DEVICE = torch.device("cuda", gpu_id)
    torch.cuda.set_device(_DEVICE)


def _get_task(case_name: str) -> dict:
    if case_name not in _TASK_CACHE:
        _TASK_CACHE[case_name] = load_task_nested(case_name)
    return _TASK_CACHE[case_name]


def _get_bodi_assets(case_name: str, task: dict) -> tuple:
    if case_name not in _BODI_CACHE:
        from run_bodi_descriptors import distance_tables, DESCRIPTOR_WEIGHT

        tables, _ = distance_tables(task["arrays"], DESCRIPTOR_WEIGHT)
        t_tables = [torch.as_tensor(tab, dtype=torch.double, device=_DEVICE) for tab in tables]
        t_codes = torch.as_tensor(task["codes"], dtype=torch.long, device=_DEVICE)
        counts = [len(b) for b in task["arrays"]]
        _BODI_CACHE[case_name] = (t_tables, t_codes, counts)
    return _BODI_CACHE[case_name]


def _propose_bodi(case_name: str, task: dict, ids: list[int], q: int, seed: int) -> list[int]:
    import run_bodi as ref
    from bodi import Posterior
    from botorch.acquisition import qLogExpectedImprovement
    from botorch.optim import optimize_acqf_discrete
    from botorch.sampling import SobolQMCNormalSampler

    t_tables, t_codes, counts = _get_bodi_assets(case_name, task)
    n_rows = len(t_codes)
    batch_seed = 10000 * seed + len(ids) // q
    anchors = torch.as_tensor(ref.sample_dictionary(counts, batch_seed), dtype=torch.long, device=_DEVICE)
    x = torch.zeros((n_rows, ref.DICTIONARY_SIZE), dtype=torch.double, device=_DEVICE)
    for j, tab in enumerate(t_tables):
        x += tab[t_codes[:, j, None], anchors[None, :, j]]
    x /= len(t_tables)
    y = torch.as_tensor(task["score"][ids], dtype=torch.double)
    model, best = ref.fit_model(x[ids].cpu(), y)
    pool = np.setdiff1d(np.arange(n_rows), ids)
    with torch.no_grad():
        cache = Posterior(model, x, ids)
        samp = SobolQMCNormalSampler(torch.Size([ref.SOBOL_SAMPLES]), seed=batch_seed)
        acq = qLogExpectedImprovement(cache, best_f=best.to(_DEVICE), sampler=samp)
        chosen, _ = optimize_acqf_discrete(
            acq,
            q=q,
            choices=torch.as_tensor(pool[:, None], dtype=torch.double, device=_DEVICE),
            max_batch_size=2048,
            unique=True,
        )
    return chosen.flatten().int().cpu().tolist()


def _run_gpu_job(job: tuple[str, str, str, str, int, str]) -> dict:
    proto, case_name, dataset, method, seed, out_root_str = job
    out_root = Path(out_root_str)
    dest = out_root / "runs" / proto / case_name / method / f"{seed:03d}.json"
    if dest.exists():
        return json.loads(dest.read_text())

    from run_order3_ablation import propose_single, propose_dye
    from finite_std_attainment import propose as propose_std

    q = PROTOCOL_Q[proto]
    task = _get_task(case_name)
    hit_mask = task["hit_mask"]
    ids = list(task["starts"][str(seed)][proto])
    assert len(ids) == q

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"bs_{proto}_{case_name}_{method}_{seed}_") as tmp:
        folder = Path(tmp)
        while not hit_mask[ids].any() and len(ids) < BUDGET:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if method == "BODi":
                batch = _propose_bodi(case_name, task, ids, q, seed)
            elif task["kind"] == "dye":
                sg_model = "HCGP" if method == "SynBO" else "GP"
                batch = propose_dye(task, ids, q, seed, 2, folder, _DEVICE, sg_model=sg_model)
            elif method == "SynBO":
                batch = propose_single(task, ids, q, seed, 2, folder, _DEVICE)
            elif method == "SynBO-std":
                batch = propose_std(task, ids, seed, folder, _DEVICE, batch_size=q)
            else:
                raise ValueError(f"Unknown method: {method}")
            assert len(batch) == q and len(set(batch)) == q and not set(batch).intersection(ids)
            ids.extend(int(i) for i in batch)

    elapsed = time.monotonic() - started
    hit = bool(hit_mask[ids[:BUDGET]].any())
    capped = min(len(ids), BUDGET)
    payload = {
        "protocol": proto,
        "q": q,
        "dataset": dataset,
        "task": case_name,
        "method": method,
        "seed": seed,
        "capped_experiments": int(capped),
        "hit": hit,
        "ids": [int(i) for i in ids[:BUDGET]],
        "elapsed_seconds": round(elapsed, 3),
    }
    write_json_atomic(dest, payload)
    return payload


def _stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _paired_wilcoxon_pratt(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(diff == 0):
        return 1.0
    res = wilcoxon(diff, zero_method="pratt", alternative="two-sided")
    return float(res.pvalue)


def summarize(out_root: Path) -> None:
    rows = []
    runs_dir = out_root / "runs"
    if runs_dir.exists():
        for path in sorted(runs_dir.rglob("*.json")):
            rec = json.loads(path.read_text())
            rows.append(
                {
                    "protocol": rec["protocol"],
                    "q": rec["q"],
                    "dataset": rec["dataset"],
                    "task": rec["task"],
                    "method": rec["method"],
                    "seed": rec["seed"],
                    "capped_experiments": rec["capped_experiments"],
                    "hit": bool(rec["hit"]),
                    "elapsed_seconds": rec.get("elapsed_seconds", 0.0),
                }
            )
    if not rows:
        print("No completed runs found yet.")
        return

    df_new = pd.DataFrame(rows)
    df_new.to_csv(out_root / "campaigns.csv.gz", index=False, compression="gzip")

    # Load locked q=2 reference from results/main/campaigns.csv.gz
    main_camp = pd.read_csv(MAIN_RESULTS / "campaigns.csv.gz")
    main_camp = main_camp[main_camp["method"].isin(ALL_METHODS)].copy()
    # Keep locked primary representations (exclude onehot duplicates if any)
    primary_reps = {
        "B-H": "dft",
        "Suzuki": "dft",
        "CHA": "dft",
        "Ir-Br": "Mordred 2D",
        "TrpB": "Atchley",
        "dye_lasers": "archived fragment descriptors",
    }
    keep_mask = main_camp.apply(
        lambda r: (r["method"] == "Random") or (r["representation"] == primary_reps[r["dataset"]]),
        axis=1,
    )
    main_camp = main_camp[keep_mask].copy()
    main_camp["protocol"] = "q2"
    main_camp["q"] = 2
    main_camp = main_camp[
        ["protocol", "q", "dataset", "task", "method", "seed", "capped_experiments", "hit"]
    ]

    df_all = pd.concat([main_camp, df_new[main_camp.columns]], ignore_index=True)

    summary_rows = []
    for proto, q in [("q1", 1), ("q2", 2), ("q5", 5)]:
        sub_p = df_all[df_all["protocol"] == proto]
        if sub_p.empty:
            continue
        for dataset in DATASET_ORDER:
            sub_d = sub_p[sub_p["dataset"] == dataset]
            if sub_d.empty:
                continue
            synbo_d = sub_d[sub_d["method"] == "SynBO"]
            for method in ALL_METHODS:
                sub_m = sub_d[sub_d["method"] == method]
                if sub_m.empty:
                    continue
                n_traj = len(sub_m)
                mean_exp = float(sub_m["capped_experiments"].mean())
                med_exp = float(sub_m["capped_experiments"].median())
                hits = int(sub_m["hit"].sum())
                extra = None
                p_raw = None
                if method != "SynBO" and not synbo_d.empty:
                    if dataset == "B-H":
                        s_seed = synbo_d.groupby("seed")["capped_experiments"].mean()
                        m_seed = sub_m.groupby("seed")["capped_experiments"].mean()
                        common = s_seed.index.intersection(m_seed.index)
                        if len(common) > 0:
                            extra = float((m_seed.loc[common] - s_seed.loc[common]).mean())
                            p_raw = _paired_wilcoxon_pratt(
                                m_seed.loc[common].to_numpy(), s_seed.loc[common].to_numpy()
                            )
                    else:
                        s_seed = synbo_d.set_index("seed")["capped_experiments"]
                        m_seed = sub_m.set_index("seed")["capped_experiments"]
                        common = s_seed.index.intersection(m_seed.index)
                        if len(common) > 0:
                            extra = float((m_seed.loc[common] - s_seed.loc[common]).mean())
                            p_raw = _paired_wilcoxon_pratt(
                                m_seed.loc[common].to_numpy(), s_seed.loc[common].to_numpy()
                            )
                summary_rows.append(
                    {
                        "protocol": proto,
                        "q": q,
                        "dataset": dataset,
                        "method": method,
                        "trajectories": n_traj,
                        "mean_experiments": round(mean_exp, 2),
                        "median_experiments": round(med_exp, 1),
                        "hits": hits,
                        "extra_vs_synbo": round(extra, 2) if extra is not None else 0.0,
                        "p_raw": p_raw,
                        "stars": _stars(p_raw),
                    }
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_root / "summary.csv", index=False)

    print("\n=== BATCH-SIZE STUDY SUMMARY (q=1, q=2 [locked], q=5) ===")
    for proto in ["q1", "q2", "q5"]:
        sp = summary_df[summary_df["protocol"] == proto]
        if sp.empty:
            continue
        print(f"\n--- Protocol {proto} ---")
        for dataset in DATASET_ORDER:
            sd = sp[sp["dataset"] == dataset]
            if sd.empty:
                continue
            parts = []
            for method in ALL_METHODS:
                row = sd[sd["method"] == method]
                if row.empty:
                    continue
                r = row.iloc[0]
                st = r["stars"] if method != "SynBO" else ""
                parts.append(f"{method}: {r['mean_experiments']:.2f}{st} ({r['hits']}/{r['trajectories']})")
            print(f"  {dataset:10s} | " + " | ".join(parts))
        # Macro average across completed datasets
        print("  Macro mean across datasets:")
        for method in ALL_METHODS:
            sm = sp[sp["method"] == method]
            if len(sm) == len(DATASET_ORDER):
                print(
                    f"    {method:10s}: macro_mean={sm['mean_experiments'].mean():.2f}, "
                    f"total_hits={sm['hits'].sum()}/{sm['trajectories'].sum()}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocols", nargs="+", default=["q5", "q1"], choices=["q1", "q5"])
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--cases", nargs="+", default=[c[0] for c in CASES])
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--workers-per-gpu", type=int, default=6)
    parser.add_argument("--max-seeds", type=int, default=None)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(RESULTS_ROOT)
        return

    selected_cases = [
        (c, d, min(n, args.max_seeds) if args.max_seeds else n)
        for c, d, n in CASES
        if c in set(args.cases)
    ]

    if "Random" in args.methods:
        run_random_all(args.protocols, selected_cases, RESULTS_ROOT)
        print("Random baselines complete.", flush=True)

    gpu_methods = [m for m in args.methods if m != "Random"]
    if not gpu_methods:
        summarize(RESULTS_ROOT)
        return

    # Build job list ordered heavy-first (LPT) to avoid tail stragglers across GPU workers
    heavy_order = {
        "dye_lasers": 0,
        "TrpB": 1,
        "Ir-Br": 2,
        "CHA": 3,
        "Suzuki": 4,
        "BH1": 5,
        "BH2": 6,
        "BH3": 7,
        "BH4": 8,
        "BH5": 9,
    }
    method_order = {"SynBO-std": 0, "SynBO": 1, "BODi": 2}
    proto_order = {"q1": 0, "q5": 1}
    jobs = []
    for proto in args.protocols:
        for case_name, dataset, n_seeds in selected_cases:
            for method in gpu_methods:
                for seed in range(1, n_seeds + 1):
                    dest = RESULTS_ROOT / "runs" / proto / case_name / method / f"{seed:03d}.json"
                    if not dest.exists():
                        jobs.append((proto, case_name, dataset, method, seed, str(RESULTS_ROOT)))
    jobs.sort(key=lambda j: (heavy_order.get(j[1], 99), proto_order.get(j[0], 9), method_order.get(j[3], 9), j[4]))

    total = len(jobs)
    print(f"Pending GPU jobs: {total} across protocols={args.protocols}, methods={gpu_methods}", flush=True)
    if total == 0:
        summarize(RESULTS_ROOT)
        return

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    pools = [
        ProcessPoolExecutor(
            max_workers=args.workers_per_gpu,
            mp_context=mp.get_context("spawn"),
            initializer=_init_gpu_worker,
            initargs=(g,),
        )
        for g in gpus
    ]

    started = time.monotonic()
    done = 0
    errors = 0
    last_log = started
    try:
        futures = [pools[i % len(pools)].submit(_run_gpu_job, job) for i, job in enumerate(jobs)]
        for fut in as_completed(futures):
            try:
                rec = fut.result()
                done += 1
            except Exception as exc:
                errors += 1
                print(f"JOB ERROR ({errors}): {exc!r}", flush=True)
            now = time.monotonic()
            if done == total or (now - last_log) >= 25.0:
                elapsed = now - started
                rate = done / max(elapsed, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(
                    f"[{elapsed:6.1f}s] {done}/{total} ({100*done/total:5.1f}%) "
                    f"rate={rate:.2f} jobs/s ETA={eta/60:.1f}m errors={errors}",
                    flush=True,
                )
                last_log = now
    finally:
        for pool in pools:
            pool.shutdown(wait=True)

    if errors:
        raise RuntimeError(f"{errors} GPU jobs failed")
    summarize(RESULTS_ROOT)


if __name__ == "__main__":
    main()
