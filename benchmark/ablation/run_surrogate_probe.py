"""Run locked-protocol surrogate mechanism probe (learning curves, response locality,
shared-factor transfer, and n=20 full-grid reconstruction) on BH1, Suzuki, CHA, and Ir-Br.

Uses the exact locked production protocol:
  - Locked primary descriptors (Z-score continuous, raw 0/1 indicators)
  - Pairwise d_rms Matérn-5/2 lengthscale prior (Gamma(3, 3/d_rms), floor 0.5)
  - Per-objective Yeo-Johnson + standardization (n >= 6; linear Z-score for n < 6)

Run:
    source .venv/bin/activate
    python benchmark/ablation/run_surrogate_probe.py --workers 8 --gpus 4
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROTO_DIR = HERE / "protocol/protocol_a"
TARGET_DIR = HERE.parent / "optimization/runners"
sys.path.insert(0, str(PROTO_DIR))
sys.path.insert(0, str(TARGET_DIR))

import distance_calibrated as protocol
import run_order3_ablation as bench
from finite_std_attainment import StandardPosterior
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.sg_model import GPSurrogateModel, HCGPSurrogateModel

OUT_DIR = HERE / "results/surrogate_probe"
CASES = ("BH1", "Suzuki", "CHA", "Ir-Br")
N_GRID_FULL = [2, 4, 6, 10, 15, 20, 30, 50, 80, 100, 200, 500]
MODELS = ("std", "hcgp1", "hcgp2", "hcgp3")
N_PAIRS = 50_000


def fit_locked_surrogate(task: dict, selected: np.ndarray, model_name: str, device: torch.device):
    dims = [a.shape[1] for a in task["arrays"]]
    x = torch.as_tensor(bench.assemble_descriptors(task, selected), dtype=torch.double, device=device)
    y = torch.as_tensor(standardize_outcomes(task["outcomes"][selected]), dtype=torch.double, device=device)
    geom = task.get("prior_geometry") or LibraryGeometry.from_codes(task["arrays"], task["codes"])

    if model_name == "std":
        surrogate = GPSurrogateModel(num_dims=sum(dims), device=device)
    else:
        order = int(model_name[-1])
        surrogate = HCGPSurrogateModel(device=device, num_dims=sum(dims), descriptor_dims=dims, max_order=order)
    surrogate._geometry = geom

    def safe_fit(mll):
        try:
            return fit_gpytorch_mll(mll)
        except ModelFittingError:
            return fit_gpytorch_mll(mll, max_attempts=20)

    with patch("synbo.algorithm.sg_model.fit_gpytorch_mll", safe_fit):
        surrogate.fit(x, y)

    # Move fitted model parameters to CPU for factor-table lookup, then evaluate posterior on device
    surrogate.model.to("cpu")
    if model_name == "std":
        post = StandardPosterior(surrogate.model, task["codes"], task["arrays"], selected.tolist(), device)
    else:
        post = bench.FiniteHCKernelPosterior(surrogate.model, task["codes"], task["arrays"], selected.tolist(), device)
    return surrogate, post


def evaluate_job(args):
    case, split_id, gpu_id = args
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")

    if gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    t0 = time.monotonic()
    task, _ = protocol.load_case(case, "native")
    n_total = len(task["codes"])
    y_all = np.asarray(task["outcomes"], dtype=float).reshape(-1)
    codes = np.asarray(task["codes"], dtype=np.int64)
    d = codes.shape[1]

    n_list = [n for n in N_GRID_FULL if n <= n_total - 200]
    rng = np.random.default_rng(202600 + split_id * 37 + CASES.index(case) * 997)
    perm = rng.permutation(n_total)
    max_n = max(n_list)
    heldout = perm[max_n:]

    rng_pairs = np.random.default_rng(900000 + split_id * 13 + CASES.index(case) * 101)
    idx_a = rng_pairs.integers(0, len(heldout), size=N_PAIRS)
    idx_b = rng_pairs.integers(0, len(heldout) - 1, size=N_PAIRS)
    idx_b = np.where(idx_b >= idx_a, idx_b + 1, idx_b)
    pair_i = heldout[idx_a]
    pair_j = heldout[idx_b]
    neg_dy = -np.abs(y_all[pair_i] - y_all[pair_j])

    ci_t = torch.as_tensor(codes[pair_i], dtype=torch.long, device=device)
    cj_t = torch.as_tensor(codes[pair_j], dtype=torch.long, device=device)

    y_ho = y_all[heldout]
    top5_thresh = np.quantile(y_ho, 0.95)
    top5_mask = y_ho >= top5_thresh
    k_top5 = max(1, int(top5_mask.sum()))

    rows = []
    shared_rows = []
    grid_snap = None
    active_models = ("std", "hcgp1", "hcgp2") if d == 2 else MODELS

    for n in n_list:
        train_idx = perm[:n]
        for m in active_models:
            torch.manual_seed(1000 + split_id * 17 + n)
            _, post = fit_locked_surrogate(task, train_idx, m, device)
            with torch.no_grad():
                pred_all = post.marginals.cpu().numpy()
                pred_ho = pred_all[heldout]
                rho = float(spearmanr(pred_ho, y_ho).statistic)

                top_pred_idx = np.argpartition(pred_ho, -k_top5)[-k_top5:]
                recall5 = float(top5_mask[top_pred_idx].mean())

                k_ij = post.cov(ci_t, cj_t).cpu().numpy()
                k_ii = post.cov(ci_t, ci_t).cpu().numpy()
                k_jj = post.cov(cj_t, cj_t).cpu().numpy()
                k_norm = k_ij / np.sqrt(np.maximum(k_ii * k_jj, 1e-18))
                loc_r = float(pearsonr(k_norm, neg_dy).statistic) if np.std(k_norm) > 1e-12 else 0.0

                rows.append({
                    "case": case,
                    "split": split_id,
                    "n": n,
                    "model": m,
                    "spearman": rho,
                    "top5_recall": recall5,
                    "locality_r": loc_r,
                })

                if n == 20:
                    c_ho = torch.as_tensor(codes[heldout], dtype=torch.long, device=device)
                    c_tr = torch.as_tensor(codes[train_idx], dtype=torch.long, device=device)
                    k_mat = post.cov(c_ho[:, None, :], c_tr[None, :, :]).cpu().numpy()
                    k_ho_diag = post.cov(c_ho, c_ho).cpu().numpy()[:, None]
                    k_tr_diag = post.cov(c_tr, c_tr).cpu().numpy()[None, :]
                    k_mat_norm = k_mat / np.sqrt(np.maximum(k_ho_diag * k_tr_diag, 1e-18))

                    shared_cnt = (codes[heldout][:, None, :] == codes[train_idx][None, :, :]).sum(axis=-1)
                    max_shared = shared_cnt.max(axis=1)
                    max_k = k_mat_norm.max(axis=1)

                    for s in range(d):
                        mask_pair = shared_cnt == s
                        mean_k_pair = float(k_mat_norm[mask_pair].mean()) if mask_pair.any() else np.nan
                        mask_cand = max_shared == s
                        if mask_cand.sum() >= 15:
                            rho_s = float(spearmanr(pred_ho[mask_cand], y_ho[mask_cand]).statistic)
                            max_k_s = float(max_k[mask_cand].mean())
                        else:
                            rho_s = np.nan
                            max_k_s = np.nan
                        shared_rows.append({
                            "case": case,
                            "split": split_id,
                            "model": m,
                            "shared_factors": s,
                            "mean_pair_k": mean_k_pair,
                            "mean_max_k": max_k_s,
                            "stratified_spearman": rho_s,
                            "n_cands": int(mask_cand.sum()),
                        })

                    if split_id == 0 and m in ("std", "hcgp2") and case in ("BH1", "CHA"):
                        if grid_snap is None:
                            grid_snap = {
                                "case": case,
                                "train_idx": train_idx.tolist(),
                                "y_true": y_all.tolist(),
                                "preds": {},
                            }
                        grid_snap["preds"][m] = pred_all.tolist()

    return case, split_id, time.monotonic() - t0, rows, shared_rows, grid_snap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--splits", type=int, default=20)
    args = parser.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (case, s, (i % args.gpus) if args.gpus > 0 else -1)
        for i, (case, s) in enumerate((c, s) for c in CASES for s in range(args.splits))
    ]
    all_rows, all_shared, snaps = [], [], {}

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(evaluate_job, job) for job in jobs]
        for fut in as_completed(futs):
            case, split_id, dt, rows, srows, snap = fut.result()
            all_rows.extend(rows)
            all_shared.extend(srows)
            if snap is not None:
                c = snap["case"]
                if c not in snaps:
                    snaps[c] = snap
                else:
                    snaps[c]["preds"].update(snap["preds"])
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] last={case} split={split_id} ({dt:.1f}s), elapsed={time.monotonic()-t0:.1f}s", flush=True)

    df_curve = pd.DataFrame(all_rows)
    df_shared = pd.DataFrame(all_shared)
    df_curve.to_csv(OUT_DIR / "learning_curves.csv", index=False)
    df_shared.to_csv(OUT_DIR / "shared_factor_n20.csv", index=False)
    (OUT_DIR / "grid_snapshots_n20.json").write_text(json.dumps(snaps))

    print(f"\nFinished {len(jobs)} jobs in {time.monotonic() - t0:.1f}s")
    print("\n=== Summary at n = 10, 20, 50, 100, 500 ===")
    summary = (
        df_curve[df_curve["n"].isin([10, 20, 50, 100, 500])]
        .groupby(["case", "n", "model"])[["spearman", "top5_recall", "locality_r"]]
        .mean()
        .round(3)
    )
    print(summary.to_string())

    print("\n=== Shared-factor kernel similarity at n = 20 ===")
    s_sum = (
        df_shared[df_shared["model"].isin(["std", "hcgp2"])]
        .groupby(["case", "shared_factors", "model"])[["mean_pair_k", "stratified_spearman"]]
        .mean()
        .round(3)
    )
    print(s_sum.to_string())


if __name__ == "__main__":
    main()
