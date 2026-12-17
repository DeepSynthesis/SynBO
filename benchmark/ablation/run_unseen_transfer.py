"""Upgraded P2-1: Rich-Component (>=8 levels) Unseen-Component Extrapolation & Closed-Loop Transfer BO.

Part A (Offline Zero-Shot vs. In-Domain Ceiling):
  - Restricted strictly to rich chemical/biological factors with >= 8 distinct levels
    (avoids 2-level identifiability artifacts on 4-level factors).
  - Compares zero-shot unseen-level within-context Spearman rho against:
      * Lower bound: One-hot (strictly 0.000 by symmetry)
      * Upper bound: In-domain ceiling (same N_train=60 sampled across all levels)
    and reports Transfer Recovery Ratio = rho_unseen / rho_indomain.

Part B (Closed-Loop Historical -> Unseen-Component Transfer BO):
  - Conditions all 4 locked (d_rms + YJ) models on the exact same N_hist=20
    historical observations from SEEN levels of the primary rich factor,
    then runs closed-loop BO (q=2, budget=60 new experiments) exclusively inside
    the UNSEEN-level candidate subspace until first target hit.
  - Primary metric: capped new experiments to first hit (min(T_new, 60)) + hits.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/ablation/protocol/protocol_a"))
sys.path.insert(0, str(REPO / "benchmark/optimization/runners"))
sys.path.insert(0, str(REPO / "benchmark/optimization"))

import distance_calibrated as proto
import run_order3_ablation as bench
from finite_std_attainment import propose as propose_std
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.sg_model import GPSurrogateModel, HCGPSurrogateModel
from utils.significance import signed_rank_exact

BASE_DIR = Path(__file__).resolve().parent
TABLES_DIR = BASE_DIR / "tables"
RUNS_A = BASE_DIR / "runs" / "holdout_extrapolation_v2_offline"
RUNS_B = BASE_DIR / "runs" / "holdout_extrapolation_v2_transfer_bo"

# Primary rich chemical factor (>= 8 levels) per dataset for Transfer BO
PRIMARY_RICH_FACTOR = {
    "BH1": 1, "BH2": 1, "BH3": 1, "BH4": 1, "BH5": 1,  # 22 additives
    "Suzuki": 1,     # 12 ligands
    "CHA": 3,        # 12 ligands
    "Ir-Br": 0,      # 48 substrates
    "TrpB": 0,       # 20 amino acids (site 0)
    "dye_lasers": 2, # 19 fragment-C blocks
}

N_TRAIN_A = 60
N_HIST_B = 20
BUDGET_B = 60
Q_B = 2

_DATA = {}
_DEV = None


def init_cpu():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    warnings.filterwarnings("ignore")


def init_gpu(gpu: int):
    global _DEV
    init_cpu()
    torch.cuda.set_device(gpu)
    _DEV = torch.device("cuda", gpu)


def within_context_spearman(codes_te: np.ndarray, factor_idx: int, score: np.ndarray, y_true: np.ndarray) -> float:
    other_cols = [j for j in range(codes_te.shape[1]) if j != factor_idx]
    groups: dict[tuple, list[int]] = {}
    for i, row in enumerate(codes_te):
        key = tuple(int(row[j]) for j in other_cols)
        groups.setdefault(key, []).append(i)
    rhos = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        yt = y_true[idxs]
        ys = score[idxs]
        if np.std(yt) < 1e-12:
            continue
        if np.std(ys) < 1e-12:
            rhos.append(0.0)
        else:
            r = float(spearmanr(ys, yt).statistic)
            rhos.append(r if np.isfinite(r) else 0.0)
    return float(np.mean(rhos)) if rhos else 0.0


def fit_and_predict(task, train_idx, test_idx, model_kind: str, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cpu = torch.device("cpu")
    x_tr = torch.as_tensor(bench.assemble_descriptors(task, train_idx), dtype=torch.double)
    x_te = torch.as_tensor(bench.assemble_descriptors(task, test_idx), dtype=torch.double)
    y_raw = task["outcomes"][train_idx]
    y_std = standardize_outcomes(y_raw) * np.array([1.0, -1.0, 1.0]) if task["kind"] == "dye" else standardize_outcomes(y_raw)
    dims = [a.shape[1] for a in task["arrays"]]

    from botorch.exceptions.errors import ModelFittingError
    from botorch.fit import fit_gpytorch_mll
    from unittest.mock import patch
    import gpytorch

    def safe_fit(mll):
        try:
            return fit_gpytorch_mll(mll)
        except ModelFittingError:
            try:
                return fit_gpytorch_mll(mll, max_attempts=30)
            except ModelFittingError:
                with gpytorch.settings.cholesky_jitter(1e-3):
                    return fit_gpytorch_mll(mll, max_attempts=30)

    preds = []
    for obj in range(y_std.shape[1]):
        y_col = torch.as_tensor(y_std[:, obj : obj + 1], dtype=torch.double)
        if model_kind == "synbo":
            surr = HCGPSurrogateModel(num_dims=sum(dims), device=cpu, descriptor_dims=dims, max_order=2)
        else:
            surr = GPSurrogateModel(num_dims=sum(dims), device=cpu)
        surr._geometry = task["prior_geometry"]
        with patch("synbo.algorithm.sg_model.fit_gpytorch_mll", safe_fit):
            surr.fit(x_tr, y_col)
        with torch.no_grad():
            mu_parts = []
            for start in range(0, len(x_te), 2048):
                mu_parts.append(surr.model.posterior(x_te[start : start + 2048]).mean.squeeze(-1).cpu().numpy())
            preds.append(np.concatenate(mu_parts))
    preds = np.stack(preds, axis=1)
    return preds[:, 0] if preds.shape[1] == 1 else preds.mean(axis=1)


def run_part_a_trial(job):
    case, trial_id, f_idx, tr_unseen, tr_indomain, te_idx = job
    cache = RUNS_A / case / f"trial_{trial_id:03d}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    task_nat = _DATA[case]["native"]
    task_oh = _DATA[case]["onehot"]
    codes_te = task_nat["codes"][te_idx]
    if task_nat["kind"] == "dye":
        y_true = (standardize_outcomes(task_nat["outcomes"]) * np.array([1.0, -1.0, 1.0]))[te_idx].mean(axis=1)
    else:
        y_true = task_nat["outcomes"][te_idx, 0]

    res = dict(case=case, dataset="B-H" if case.startswith("BH") else case, trial=trial_id, factor=int(f_idx))
    for regime, tr_idx in [("unseen", tr_unseen), ("indomain", tr_indomain)]:
        for label, task, mk in [("synbo_desc", task_nat, "synbo"), ("std_desc", task_nat, "std"),
                                ("synbo_oh", task_oh, "synbo"), ("std_oh", task_oh, "std")]:
            sc = fit_and_predict(task, tr_idx, te_idx, mk, seed=30000 + trial_id)
            res[f"{regime}_{label}_rho_w"] = round(within_context_spearman(codes_te, f_idx, sc, y_true), 6)

    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(res) + "\n")
    tmp.replace(cache)
    return res


def run_part_a():
    jobs = []
    for case in proto.CASES:
        t_nat = _DATA[case]["native"]
        codes = t_nat["codes"]
        hits = t_nat["hit_mask"]
        rich_factors = [j for j, a in enumerate(t_nat["arrays"]) if len(a) >= 8]
        n_trials = 20 if case.startswith("BH") else 60
        rng = np.random.default_rng(7700 + sum(ord(c) for c in case))
        created, attempts = 0, 0
        while created < n_trials and attempts < 5000:
            attempts += 1
            f_idx = rich_factors[created % len(rich_factors)]
            n_lv = len(t_nat["arrays"][f_idx])
            n_hold = max(3, int(round(0.25 * n_lv)))
            held = np.sort(rng.choice(n_lv, size=n_hold, replace=False))
            is_te = np.isin(codes[:, f_idx], held)
            te_idx = np.flatnonzero(is_te)
            tr_pool_unseen = np.flatnonzero(~is_te)
            if hits[te_idx].sum() == 0 or len(tr_pool_unseen) < N_TRAIN_A:
                continue
            # Keep evaluation pool bounded on TrpB while preserving complete within-context groups!
            if len(te_idx) > 3000:
                other_cols = [j for j in range(codes.shape[1]) if j != f_idx]
                hit_contexts = np.unique(codes[te_idx[hits[te_idx]]][:, other_cols], axis=0)
                if len(hit_contexts) > 150:
                    hit_contexts = hit_contexts[rng.choice(len(hit_contexts), 150, replace=False)]
                ctx_set = {tuple(r) for r in hit_contexts}
                keep = [i for i in te_idx if tuple(codes[i, other_cols]) in ctx_set]
                te_idx = np.array(sorted(keep), dtype=int)
            # Sample N_TRAIN_A from seen levels (unseen regime)
            if case == "TrpB":
                # Realistic mid-campaign screen: 10 non-hit active seen reactions (0.05 < y < thr) + 50 random seen
                y_seen = t_nat["outcomes"][tr_pool_unseen, 0]
                act_pool = tr_pool_unseen[(y_seen > 0.05) & (~hits[tr_pool_unseen])]
                n_act = min(10, len(act_pool))
                sel_act = rng.choice(act_pool, size=n_act, replace=False)
                rem_pool = np.setdiff1d(tr_pool_unseen, sel_act)
                tr_unseen = np.sort(np.concatenate([sel_act, rng.choice(rem_pool, size=N_TRAIN_A - n_act, replace=False)]))
                # In-domain ceiling: same composition across ALL levels excluding te_idx
                all_pool = np.setdiff1d(np.arange(len(codes)), te_idx)
                y_all_p = t_nat["outcomes"][all_pool, 0]
                act_all = all_pool[(y_all_p > 0.05) & (~hits[all_pool])]
                sel_act2 = rng.choice(act_all, size=min(10, len(act_all)), replace=False)
                rem_all = np.setdiff1d(all_pool, sel_act2)
                tr_indomain = np.sort(np.concatenate([sel_act2, rng.choice(rem_all, size=N_TRAIN_A - len(sel_act2), replace=False)]))
            else:
                tr_unseen = np.sort(rng.choice(tr_pool_unseen, size=N_TRAIN_A, replace=False))
                # In-domain ceiling: hold out 25% of rows uniformly (so held levels ARE seen in training)
                # Specifically, sample N_TRAIN_A from rows NOT in a 50% sub-split of te_idx + tr_pool_unseen
                te_sub = np.sort(rng.choice(te_idx, size=max(len(held) * 2, len(te_idx) // 2), replace=False))
                in_pool = np.setdiff1d(np.arange(len(codes)), te_sub)
                tr_indomain = np.sort(rng.choice(in_pool, size=N_TRAIN_A, replace=False))
                te_idx = te_sub
            jobs.append((case, created + 1, f_idx, tr_unseen.tolist(), tr_indomain.tolist(), te_idx.tolist()))
            created += 1

    print(f"\n=== PART A: Running {len(jobs)} rich-component (>=8 levels) trials ===", flush=True)
    workers = min(40, len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=init_cpu) as pool:
        recs = list(pool.map(run_part_a_trial, jobs))
    df = pd.DataFrame(recs)
    df.to_csv(TABLES_DIR / "p2_rich_offline_trials.csv", index=False)

    rows = []
    for ds in ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]:
        sub = df[df["dataset"] == ds]
        u_syn = float(sub["unseen_synbo_desc_rho_w"].mean())
        u_std = float(sub["unseen_std_desc_rho_w"].mean())
        u_oh = float(sub["unseen_std_oh_rho_w"].mean())
        i_syn = float(sub["indomain_synbo_desc_rho_w"].mean())
        i_oh = float(sub["indomain_std_oh_rho_w"].mean())
        recov = 100.0 * u_syn / i_syn if abs(i_syn) > 1e-6 else np.nan
        p_vs_0 = float(wilcoxon(sub["unseen_synbo_desc_rho_w"].values, zero_method="pratt").pvalue)
        p_vs_std = float(wilcoxon(sub["unseen_synbo_desc_rho_w"].values - sub["unseen_std_desc_rho_w"].values, zero_method="pratt").pvalue)
        rows.append(dict(
            dataset=ds, trials=len(sub),
            unseen_synbo_desc=round(u_syn, 4), unseen_std_desc=round(u_std, 4), unseen_onehot=round(u_oh, 4),
            indomain_synbo_desc=round(i_syn, 4), indomain_onehot=round(i_oh, 4),
            recovery_pct=round(recov, 1), p_vs_onehot0=p_vs_0, p_vs_std_desc=p_vs_std,
        ))
        print(f"{ds:10s} (n={len(sub):3d}) | Unseen rho_w: SynBO(d)={u_syn:+.3f} vs std(d)={u_std:+.3f} vs OH={u_oh:.3f} "
              f"| In-domain ceiling={i_syn:+.3f} (OH={i_oh:+.3f}) | Recovery={recov:5.1f}% | p(>0)={p_vs_0:.4g} | p(vs std)={p_vs_std:.4g}",
              flush=True)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "p2_rich_offline_summary.csv", index=False)


# ================= PART B: CLOSED-LOOP TRANSFER BO =================
def run_transfer_bo_one(job):
    case, rep, model_name, seed, hist_rows, allowed_pool = job
    cache = RUNS_B / f"{rep}_{model_name}" / case / f"{seed:03d}.json"
    if cache.exists():
        return json.loads(cache.read_text())

    task = _DATA[case][rep]
    allowed_set = set(allowed_pool)
    # Build a sub-task restricted to hist_rows + allowed_pool so remaining_candidates ONLY queries unseen-level candidates!
    sub_indices = np.array(hist_rows + allowed_pool, dtype=int)
    sub_task = dict(
        task,
        codes=task["codes"][sub_indices],
        outcomes=task["outcomes"][sub_indices],
        hit_mask=task["hit_mask"][sub_indices],
    )
    if "top005_mask" in task:
        sub_task["top005_mask"] = task["top005_mask"][sub_indices]

    # Initial selected indices in sub_task are 0..N_HIST_B-1 (all strictly in seen levels, 0 hits)
    rows = list(range(len(hist_rows)))
    np.random.seed(seed)
    random.seed(seed)
    t0 = time.monotonic()

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        new_evals = 0
        hit = False
        while new_evals < BUDGET_B:
            torch.manual_seed(seed)
            if sub_task["kind"] == "dye":
                gp = "HCGP" if model_name == "synbo" else "GP"
                batch = bench.propose_dye(sub_task, rows, Q_B, seed, 2, folder, _DEV, sg_model=gp)
            elif model_name == "synbo":
                batch = bench.propose_single(sub_task, rows, Q_B, seed, 2, folder, _DEV)
            else:
                batch = propose_std(sub_task, rows, seed, folder, _DEV, batch_size=Q_B)
            rows.extend(batch)
            new_evals += len(batch)
            if sub_task["hit_mask"][batch].any():
                hit = True
                break

    rec = dict(
        case=case, dataset="B-H" if case.startswith("BH") else case,
        rep=rep, model=model_name, seed=seed,
        new_cost=min(new_evals, BUDGET_B) if hit else BUDGET_B,
        hit=hit, seconds=round(time.monotonic() - t0, 2),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.replace(cache)
    return rec


def run_part_b():
    jobs = []
    # Build paired cold-start splits per case (B-H: 10 seeds x 5 tasks = 50; others: 50 seeds)
    for case in proto.CASES:
        t_nat = _DATA[case]["native"]
        codes = t_nat["codes"]
        hits = t_nat["hit_mask"]
        f_idx = PRIMARY_RICH_FACTOR[case]
        n_lv = len(t_nat["arrays"][f_idx])
        n_seeds = 10 if case.startswith("BH") else 50
        n_hold = max(3, int(round(0.30 * n_lv)))

        rng = np.random.default_rng(9900 + sum(ord(c) for c in case))
        created, attempts = 0, 0
        while created < n_seeds and attempts < 5000:
            attempts += 1
            held = np.sort(rng.choice(n_lv, size=n_hold, replace=False))
            is_unseen = np.isin(codes[:, f_idx], held)
            unseen_idx = np.flatnonzero(is_unseen)
            seen_idx = np.flatnonzero(~is_unseen)
            # Require at least 1 hit in unseen pool, and historical pool excludes hits so campaign starts cold
            seen_nonhit = seen_idx[~hits[seen_idx]]
            if hits[unseen_idx].sum() == 0 or len(seen_nonhit) < N_HIST_B or len(unseen_idx) < BUDGET_B:
                continue
            # Uniform un-enriched protocol across all datasets (including full unseen TrpB subspace)
            hist_rows = np.sort(rng.choice(seen_nonhit, size=N_HIST_B, replace=False))
            allowed = unseen_idx
            created += 1
            for rep in ("native", "onehot"):
                for m in ("synbo", "std"):
                    jobs.append((case, rep, m, created, hist_rows.tolist(), allowed.tolist()))

    # Run single-obj first, then dye_lasers
    single_jobs = [j for j in jobs if j[0] != "dye_lasers"]
    dye_jobs = [j for j in jobs if j[0] == "dye_lasers"]
    n_gpus = torch.cuda.device_count()
    recs = []
    for label, batch_jobs, wpg in [("single-obj", single_jobs, 8), ("dye_lasers", dye_jobs, 6)]:
        t0 = time.monotonic()
        print(f"\n=== PART B ({label}): Running {len(batch_jobs)} closed-loop transfer BO campaigns ===", flush=True)
        pools = [ProcessPoolExecutor(wpg, mp_context=mp.get_context("fork"), initializer=init_gpu, initargs=(g,))
                 for g in range(n_gpus)]
        try:
            futs = [pools[i % n_gpus].submit(run_transfer_bo_one, j) for i, j in enumerate(batch_jobs)]
            recs.extend(f.result() for f in futs)
        finally:
            for p in pools:
                p.shutdown()
        print(f"Finished {label} in {time.monotonic() - t0:.1f}s", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(TABLES_DIR / "p2_transfer_bo_campaigns.csv", index=False)

    summary = []
    print("\n=== PART B SUMMARY: Warm-Start (20 seen) -> Unseen-Component BO (budget=60) ===")
    for ds in ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]:
        sub = df[df["dataset"] == ds]
        arm_vals = {}
        row = dict(dataset=ds)
        for rep, m, tag in [("native", "synbo", "synbo_desc"), ("native", "std", "std_desc"),
                            ("onehot", "synbo", "synbo_oh"), ("onehot", "std", "std_oh")]:
            s = sub[(sub["rep"] == rep) & (sub["model"] == m)].sort_values(["case", "seed"])
            row[f"{tag}_mean"] = round(float(s["new_cost"].mean()), 2)
            row[f"{tag}_hits"] = int(s["hit"].sum())
            row[f"{tag}_n"] = len(s)
            if ds == "B-H":
                arm_vals[tag] = s.groupby("seed")["new_cost"].sum().sort_index().values.astype(float)
            else:
                arm_vals[tag] = s["new_cost"].values.astype(float)
        for other in ("std_desc", "synbo_oh", "std_oh"):
            row[f"diff_vs_{other}"] = round(row["synbo_desc_mean"] - row[f"{other}_mean"], 2)
            row[f"p_vs_{other}"] = float(signed_rank_exact(np.rint(arm_vals["synbo_desc"] - arm_vals[other]))["p_raw"])
        summary.append(row)
        print(
            f"{ds:10s} (N={row['synbo_desc_n']:2d}) | SynBO(d)={row['synbo_desc_mean']:5.2f}({row['synbo_desc_hits']:2d}) "
            f"| std(d)={row['std_desc_mean']:5.2f}({row['std_desc_hits']:2d}) [d={row['diff_vs_std_desc']:+6.2f}, p={row['p_vs_std_desc']:.4g}] "
            f"| SynBO(OH)={row['synbo_oh_mean']:5.2f}({row['synbo_oh_hits']:2d}) [d={row['diff_vs_synbo_oh']:+6.2f}, p={row['p_vs_synbo_oh']:.4g}] "
            f"| std(OH)={row['std_oh_mean']:5.2f}({row['std_oh_hits']:2d}) [d={row['diff_vs_std_oh']:+6.2f}, p={row['p_vs_std_oh']:.4g}]",
            flush=True,
        )
    pd.DataFrame(summary).to_csv(TABLES_DIR / "p2_transfer_bo_summary.csv", index=False)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for case in proto.CASES:
        t_nat, _ = proto.load_case(case, "native")
        t_oh, _ = proto.load_case(case, "onehot")
        _DATA[case] = {"native": t_nat, "onehot": t_oh}
    run_part_a()
    run_part_b()
    print("\nUPGRADED P2-1 COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
