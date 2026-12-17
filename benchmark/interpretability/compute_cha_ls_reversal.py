"""Compute exact 50-seed SynBO (HCGP, n=60) predicted Ligand x Solvent marginal yield surface on CHA.

Uses the exact locked Protocol A trajectory from run_cha_attribution.py (seeds 1..50, q=2, budget=60)
and saves:
  - benchmark/interpretability/results/cha/ligand_solvent_surface_n60.csv
  - benchmark/interpretability/results/cha/ligand_solvent_reversal_n60.json
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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
sys.path.insert(0, str(ROOT / "benchmark/optimization/runners"))

from botorch.sampling.normal import SobolQMCNormalSampler
from finite_hc_attainment import FiniteHCPosterior
from synbo.algorithm.acq_function import EIAcquisitionFunction
from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
from synbo.algorithm.outcome import OutcomeStandardizer
from synbo.algorithm.sg_model import HCGPSurrogateModel

from attribution_common import hcgp_analytical_decomposition, reconstruct_hcgp_grid_z, safe_inverse_yeo_johnson
from run_cha_attribution import CHA_FACTORS, OUT_CHA, load_cha_locked

N_SEEDS = 50
TARGET_N = 60
BATCH_SIZE = 2


def run_one_seed(seed: int):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        ds = load_cha_locked()
        blocks, codes, shape = ds["blocks"], ds["codes"], ds["shape"]
        y_yield = ds["y_yield"]
        dims = [b.shape[1] for b in blocks]
        geom = LibraryGeometry.from_codes(blocks, codes)
        n_total = len(y_yield)
        X_all = np.column_stack([blocks[j][codes[:, j]] for j in range(len(blocks))])
        dev = torch.device("cpu")

        sel_bo = ds["starts"][seed][:]
        hstate = None

        while True:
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

            if n_cur == TARGET_N:
                ana_bo = hcgp_analytical_decomposition(hc_bo, blocks)
                pz_hc = reconstruct_hcgp_grid_z(hc_bo, ana_bo, shape, codes[0], X_all[0])
                pr_hc = safe_inverse_yeo_johnson(stdz_bo, pz_hc, float(y_yield.min()), float(y_yield.max()))
                # Average over base (0), concentration (3), temperature (4) -> (ligand=1, solvent=2)
                ls_pred = pr_hc.mean(axis=(0, 3, 4))
                # Also compute pure g_{L,S} double-centered interaction on physical scale
                g_ls = ls_pred - ls_pred.mean(axis=1, keepdims=True) - ls_pred.mean(axis=0, keepdims=True) + ls_pred.mean()
                return seed, ls_pred, g_ls

            remain = remaining_candidates(n_total, sel_bo, seed)
            with torch.no_grad():
                cache = FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, dev)
                sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed + n_cur)
                acq = EIAcquisitionFunction(cache, sampler, y_tr, dev)
                best, _ = acq.optimize_acqf_discrete(
                    BATCH_SIZE,
                    torch.as_tensor(remain[:, None], dtype=torch.double),
                    max_batch_size=4096,
                )
            sel_bo.extend(best.flatten().long().cpu().tolist())


def main():
    t0 = time.time()
    ds = load_cha_locked()
    lig_levs = ds["levels"][CHA_FACTORS.index("ligand")]
    sol_levs = ds["levels"][CHA_FACTORS.index("solvent")]
    y_grid = ds["y_yield"].reshape(ds["shape"])
    ls_true = y_grid.mean(axis=(0, 3, 4))
    g_ls_true = ls_true - ls_true.mean(axis=1, keepdims=True) - ls_true.mean(axis=0, keepdims=True) + ls_true.mean()

    ctx = mp.get_context("spawn")
    preds, gs = {}, {}
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
        futs = [ex.submit(run_one_seed, s) for s in range(1, N_SEEDS + 1)]
        for f in as_completed(futs):
            s, lp, gp = f.result()
            preds[s] = lp
            gs[s] = gp

    arr_p = np.stack([preds[s] for s in range(1, N_SEEDS + 1)], axis=0)  # (50, 12, 4)
    arr_g = np.stack([gs[s] for s in range(1, N_SEEDS + 1)], axis=0)

    mean_p = arr_p.mean(axis=0)
    std_p = arr_p.std(axis=0, ddof=1)
    mean_g = arr_g.mean(axis=0)

    rows = []
    for i, lig in enumerate(lig_levs):
        for j, sol in enumerate(sol_levs):
            rows.append(dict(
                ligand=lig, solvent=sol,
                true_yield=float(ls_true[i, j]),
                pred_mean=float(mean_p[i, j]),
                pred_std=float(std_p[i, j]),
                true_g_ls=float(g_ls_true[i, j]),
                pred_g_ls_mean=float(mean_g[i, j]),
            ))
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CHA / "ligand_solvent_surface_n60.csv", index=False)

    # Check reversal for CgMe-PPh vs BrettPhos in BuCN vs DMAc
    i_cg = lig_levs.index("CgMe-PPh")
    i_br = lig_levs.index("BrettPhos")
    j_bu = sol_levs.index("BuCN")
    j_dm = sol_levs.index("DMAc")

    d_cg = arr_p[:, i_cg, j_dm] - arr_p[:, i_cg, j_bu]
    d_br = arr_p[:, i_br, j_dm] - arr_p[:, i_br, j_bu]
    dd = d_cg - d_br  # 2x2 interaction contrast (>0 means DMAc favors CgMe-PPh over BrettPhos)

    summary = dict(
        true_2x2={
            "CgMe-PPh|BuCN": float(ls_true[i_cg, j_bu]),
            "CgMe-PPh|DMAc": float(ls_true[i_cg, j_dm]),
            "BrettPhos|BuCN": float(ls_true[i_br, j_bu]),
            "BrettPhos|DMAc": float(ls_true[i_br, j_dm]),
            "delta_CgMe_DMAc_minus_BuCN": float(ls_true[i_cg, j_dm] - ls_true[i_cg, j_bu]),
            "delta_BrettPhos_DMAc_minus_BuCN": float(ls_true[i_br, j_dm] - ls_true[i_br, j_bu]),
        },
        pred_2x2_mean={
            "CgMe-PPh|BuCN": float(mean_p[i_cg, j_bu]),
            "CgMe-PPh|DMAc": float(mean_p[i_cg, j_dm]),
            "BrettPhos|BuCN": float(mean_p[i_br, j_bu]),
            "BrettPhos|DMAc": float(mean_p[i_br, j_dm]),
            "delta_CgMe_DMAc_minus_BuCN": float(d_cg.mean()),
            "delta_BrettPhos_DMAc_minus_BuCN": float(d_br.mean()),
            "interaction_contrast_mean": float(dd.mean()),
        },
        sign_reversal_rate=float(((d_cg > 0) & (d_br < 0)).mean()),
        contrast_positive_rate=float((dd > 0).mean()),
        surface_pearson_r_mean=float(np.mean([np.corrcoef(ls_true.ravel(), arr_p[k].ravel())[0, 1] for k in range(N_SEEDS)])),
        g_ls_pearson_r_mean=float(np.mean([np.corrcoef(g_ls_true.ravel(), arr_g[k].ravel())[0, 1] for k in range(N_SEEDS)])),
        g_ls_mean_surface_r=float(np.corrcoef(g_ls_true.ravel(), mean_g.ravel())[0, 1]),
    )
    (OUT_CHA / "ligand_solvent_reversal_n60.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - t0:.1f}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
