"""Archive paired clipping-boundary sensitivity checks for inverse Yeo-Johnson physical-scale attribution.

Generates:
  - benchmark/interpretability/results/cha/cost_clipping_sensitivity_n40.csv (50 paired seeds)
  - benchmark/interpretability/results/cn_29k/clipping_sensitivity_n100.csv (50 paired seeds)

Run from repository root:
    source .venv/bin/activate
    python benchmark/interpretability/run_clipping_sensitivity.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmark/interpretability"))

import attribution_common as ac
import run_cha_attribution as cha_mod
import run_cn_29k_attribution as cn_mod
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.outcome import OutcomeStandardizer
from synbo.algorithm.sg_model import GPSurrogateModel, HCGPSurrogateModel


def _run_cha_cost_seed(seed: int):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        ds = cha_mod.load_cha_locked()
        blocks, codes, shape, factors = ds["blocks"], ds["codes"], ds["shape"], ds["factors"]
        y_yield, y_cost = ds["y_yield"], ds["y_cost"]
        dims = [b.shape[1] for b in blocks]
        geom = LibraryGeometry.from_codes(blocks, codes)
        n_total = len(y_yield)
        X_all = np.column_stack([blocks[j][codes[:, j]] for j in range(len(blocks))])
        start_ids = ds["starts"][seed]
        gt_c = ac.exact_fanova_tensor(y_cost.reshape(shape), max_order=2)
        d = len(blocks)
        k1 = [(j,) for j in range(d)]
        k2 = list(ac.combinations(range(d), 2))

        sel_bo = start_ids[:]
        hstate = None
        while len(sel_bo) <= 40:
            n_cur = len(sel_bo)
            torch.manual_seed(seed + n_cur)
            x_tr = torch.as_tensor(X_all[sel_bo], dtype=torch.double)
            stdz_bo = OutcomeStandardizer()
            y_tr_z = stdz_bo.fit_transform(y_yield[sel_bo])
            y_tr = torch.as_tensor(y_tr_z[:, None], dtype=torch.double)
            hc_bo = HCGPSurrogateModel(num_dims=sum(dims), device="cpu", descriptor_dims=dims, max_order=2)
            hc_bo._geometry = geom
            if hstate is not None:
                hc_bo.set_init_hparam(hstate)
            hc_bo.fit(x_tr, y_tr)
            hstate = hc_bo.hparam_state_dict()
            if n_cur == 40:
                st_c = OutcomeStandardizer()
                zc = st_c.fit_transform(y_cost[sel_bo])
                hc_c = HCGPSurrogateModel(num_dims=sum(dims), device="cpu", descriptor_dims=dims, max_order=2)
                hc_c._geometry = geom
                torch.manual_seed(seed * 2000 + n_cur)
                hc_c.fit(x_tr, torch.as_tensor(zc[:, None], dtype=torch.double))
                ana_c = ac.hcgp_analytical_decomposition(hc_c, blocks)
                pz_c = ac.reconstruct_hcgp_grid_z(hc_c, ana_c, shape, codes[0], X_all[0])

                rows = []
                for mode, lo, hi in [
                    ("train_obs_bounds", float(y_cost[sel_bo].min()), float(y_cost[sel_bo].max())),
                    ("dataset_extrema", float(y_cost.min()), float(y_cost.max())),
                    ("nonneg_unbounded", 0.0, 1e6),
                ]:
                    pr_c = ac.safe_inverse_yeo_johnson(st_c, pz_c, lo, hi)
                    vd = ac.exact_fanova_tensor(pr_c, max_order=2)
                    o1_gt = np.array([gt_c[x] for x in k1])
                    o1_e = np.array([vd[x] for x in k1])
                    o2_e = np.array([vd[x] for x in k2])
                    tot_e = max(1e-12, float(o1_e.sum() + o2_e.sum()))
                    ss_tot = float(np.sum((y_cost - y_cost.mean()) ** 2))
                    r2 = 1.0 - float(np.sum((y_cost - pr_c.ravel()) ** 2)) / ss_tot
                    rows.append(dict(
                        seed=seed, n=40, bound_mode=mode, lo=lo, hi=hi,
                        cost_o1_share=float(o1_e.sum() / tot_e),
                        cost_o2_share=float(o2_e.sum() / tot_e),
                        cost_o1_rho=ac.safe_spearman(o1_gt, o1_e),
                        cost_temp_share=float(o1_e[factors.index("temperature")] / tot_e),
                        cost_r2=r2,
                    ))
                return rows
            remain = cha_mod.remaining_candidates(n_total, sel_bo, seed)
            with torch.no_grad():
                post = cha_mod.FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, torch.device("cpu"))
                sampler = cha_mod.SobolQMCNormalSampler(torch.Size([128]), seed=seed)
                acq = cha_mod.EIAcquisitionFunction(post, sampler, y_tr, torch.device("cpu"))
                best, _ = acq.optimize_acqf_discrete(
                    cha_mod.BATCH_SIZE,
                    torch.as_tensor(remain[:, None], dtype=torch.double),
                    max_batch_size=2048,
                )
            sel_bo.extend(best.flatten().long().tolist())
        return []


def _run_cn_seed(args):
    seed, gpu_id = args
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    dev = torch.device(f"cuda:{gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    with threadpool_limits(limits=1):
        ds = cn_mod.load_cn_real_29k()
        blocks, codes, y_all = ds["blocks"], ds["codes"], ds["y"]
        dims = [b.shape[1] for b in blocks]
        geom = LibraryGeometry.from_codes(blocks, codes)
        n_total = len(y_all)
        X_all = np.column_stack([blocks[j][codes[:, j]] for j in range(len(blocks))])
        y_min_ds, y_max_ds = float(y_all.min()), float(y_all.max())

        single_groups, pair_structs, _ = ac.precompute_incomplete_structures(codes, cn_mod.FACTORS)
        gt_s, gt_p = ac.compute_incomplete_attribution(y_all, single_groups, pair_structs)
        valid_pairs = [p for p, v in gt_p.items() if np.isfinite(v)]
        gt_s_vec = np.array([gt_s[j] for j in range(len(cn_mod.FACTORS))], dtype=np.float64)
        gt_p_vec = np.array([gt_p[p] for p in valid_pairs], dtype=np.float64)
        top1_p_gt = valid_pairs[int(np.argmax(gt_p_vec))]
        top3_p_gt = set(valid_pairs[i] for i in np.argsort(gt_p_vec)[-3:])

        rng_start = np.random.default_rng(20261129 + seed)
        start_ids = rng_start.choice(n_total, size=2, replace=False).tolist()

        def eval_pred(pred_y, sel_ids):
            es, ep = ac.compute_incomplete_attribution(pred_y, single_groups, pair_structs)
            es_vec = np.array([es[j] for j in range(len(cn_mod.FACTORS))], dtype=np.float64)
            ep_vec = np.array([ep[p] for p in valid_pairs], dtype=np.float64)
            top1_est = valid_pairs[int(np.argmax(ep_vec))]
            top3_est = set(valid_pairs[i] for i in np.argsort(ep_vec)[-3:])
            ss_tot = float(np.sum((y_all - y_all.mean()) ** 2))
            r2 = 1.0 - float(np.sum((y_all - pred_y) ** 2)) / ss_tot
            mask_te = np.ones(n_total, dtype=bool)
            mask_te[sel_ids] = False
            heldout_rho = ac.safe_spearman(y_all[mask_te], pred_y[mask_te])
            return dict(
                factor_rho=ac.safe_spearman(gt_s_vec, es_vec),
                pair_rho=ac.safe_spearman(gt_p_vec, ep_vec),
                top1_pair=float(top1_est == top1_p_gt),
                top3_overlap=len(top3_est & top3_p_gt) / 3.0,
                full_r2=r2,
                heldout_rho=heldout_rho,
            )

        sel_bo = start_ids[:]
        hstate = None
        while True:
            n_cur = len(sel_bo)
            torch.manual_seed(seed + n_cur)
            x_tr = torch.as_tensor(X_all[sel_bo], dtype=torch.double)
            stdz_bo = OutcomeStandardizer()
            y_tr_z = stdz_bo.fit_transform(y_all[sel_bo])
            y_tr = torch.as_tensor(y_tr_z[:, None], dtype=torch.double)

            hc_bo = HCGPSurrogateModel(num_dims=sum(dims), device="cpu", descriptor_dims=dims, max_order=2)
            hc_bo._geometry = geom
            if hstate is not None:
                hc_bo.set_init_hparam(hstate)
            hc_bo.fit(x_tr, y_tr)
            hstate = hc_bo.hparam_state_dict()

            if n_cur == 100:
                with torch.no_grad():
                    cache = cn_mod.FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, dev)
                    pz_hc = cache.marginals.cpu().numpy()

                std_gp = GPSurrogateModel(num_dims=sum(dims), device="cpu")
                std_gp._geometry = geom
                std_ok = False
                for att in range(5):
                    try:
                        torch.manual_seed(seed * 100 + n_cur + att)
                        std_gp.fit(x_tr, y_tr)
                        std_ok = True
                        break
                    except Exception:
                        std_gp = GPSurrogateModel(num_dims=sum(dims), device="cpu")
                        std_gp._geometry = geom
                if std_ok:
                    pz_std = np.empty(n_total, dtype=np.float64)
                    with torch.no_grad():
                        for b0 in range(0, n_total, 2048):
                            b1 = min(b0 + 2048, n_total)
                            pz_std[b0:b1] = std_gp.model.posterior(
                                torch.as_tensor(X_all[b0:b1], dtype=torch.double)
                            ).mean.squeeze(-1).numpy()
                else:
                    pz_std = None

                rows = []
                for mode, lo, hi in [
                    ("physical_0_100", 0.0, 100.0),
                    ("dataset_0_98.80", y_min_ds, y_max_ds),
                    ("train_obs_bounds", float(y_all[sel_bo].min()), float(y_all[sel_bo].max())),
                ]:
                    pr_hc = ac.safe_inverse_yeo_johnson(stdz_bo, pz_hc, lo, hi)
                    rows.append(dict(seed=seed, n=100, bound_mode=mode, method="SynBO_HCGP", **eval_pred(pr_hc, sel_bo)))
                    pr_st = ac.safe_inverse_yeo_johnson(stdz_bo, pz_std, lo, hi) if pz_std is not None else np.full(n_total, float(np.mean(y_all[sel_bo])))
                    rows.append(dict(seed=seed, n=100, bound_mode=mode, method="SynBO_std", **eval_pred(pr_st, sel_bo)))
                return rows

            remain = cn_mod.remaining_candidates(n_total, sel_bo, seed)
            with torch.no_grad():
                cache = cn_mod.FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, dev)
                sampler = cn_mod.SobolQMCNormalSampler(torch.Size([128]), seed=seed + n_cur)
                acq = cn_mod.EIAcquisitionFunction(cache, sampler, y_tr.to(dev), dev)
                best, _ = acq.optimize_acqf_discrete(
                    cn_mod.BATCH_SIZE,
                    torch.as_tensor(remain[:, None], dtype=torch.double, device=dev),
                    max_batch_size=4096,
                )
            sel_bo.extend(best.flatten().long().cpu().tolist())


def main() -> None:
    t0 = time.perf_counter()
    cha_rows = []
    with ProcessPoolExecutor(max_workers=25, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_run_cha_cost_seed, range(1, 51)):
            cha_rows.extend(res)
    df_cha = pd.DataFrame(cha_rows).sort_values(["bound_mode", "seed"]).reset_index(drop=True)
    cha_out = ROOT / "benchmark/interpretability/results/cha/cost_clipping_sensitivity_n40.csv"
    df_cha.to_csv(cha_out, index=False)
    print("Saved:", cha_out)
    print(df_cha.groupby("bound_mode")[["cost_o1_share", "cost_o2_share", "cost_o1_rho", "cost_temp_share", "cost_r2"]].mean().round(4).to_string())

    cn_rows = []
    # Pick GPUs with ample free memory (fallback to all GPUs if query fails)
    free_gpus = [g for g in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(g)[0] > 12 * (1024 ** 3)]
    if not free_gpus:
        free_gpus = list(range(max(1, torch.cuda.device_count())))
    jobs = [(s, free_gpus[(s - 1) % len(free_gpus)]) for s in range(1, 51)]
    with ProcessPoolExecutor(max_workers=min(12, 4 * len(free_gpus)), mp_context=mp.get_context("spawn")) as ex:
        for fut in as_completed([ex.submit(_run_cn_seed, j) for j in jobs]):
            cn_rows.extend(fut.result())
    df_cn = pd.DataFrame(cn_rows).sort_values(["method", "bound_mode", "seed"]).reset_index(drop=True)
    cn_out = ROOT / "benchmark/interpretability/results/cn_29k/clipping_sensitivity_n100.csv"
    df_cn.to_csv(cn_out, index=False)
    print("\nSaved:", cn_out)
    print(df_cn.groupby(["method", "bound_mode"])[["factor_rho", "pair_rho", "top1_pair", "top3_overlap", "full_r2", "heldout_rho"]].mean().round(4).to_string())
    print(f"\nDone in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
