"""Publication 50-seed complete-factorial attribution benchmark on Suzuki HTE (4,608 reactions).

Mirrors the locked CHA attribution protocol (Protocol A, q=2, seeds 1..50 from
inputs/hte/Suzuki/initial_ids.json, locked Shields-Doyle 179 DFT + 2 blank indicator
descriptors with Z-score continuous scaling and raw 0/1 indicators, d_rms lengthscale
priors, and Yeo-Johnson response standardization mapped back to physical yield scale).

Outputs saved to benchmark/interpretability/results/suzuki/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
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
from synbo.algorithm.sg_model import GPSurrogateModel, HCGPSurrogateModel

from attribution_common import (
    eval_complete_local_substitution,
    exact_fanova_effects_12,
    exact_fanova_tensor,
    hcgp_analytical_decomposition,
    raw_wilcoxon_p,
    reconstruct_hcgp_grid_z,
    safe_inverse_yeo_johnson,
    safe_spearman,
    standardize_descriptor_table,
)

SUZUKI_DIR = ROOT / "benchmark/datasets/suzuki_HTE"
SUZUKI_INPUT_DIR = ROOT / "benchmark/optimization/inputs/hte/Suzuki"
OUT_SUZUKI = ROOT / "benchmark/interpretability/results/suzuki"

SUZUKI_FACTORS = ("reactant1", "reactant2", "ligand", "base", "solvent")
SUZUKI_DESC_FILES = {
    "reactant1": "reactant1_dft.csv",
    "reactant2": "reactant2_dft.csv",
    "ligand": "ligand_dft.csv",
    "base": "base_dft.csv",
    "solvent": "solvent_dft.csv",
}
N_SEEDS = 50
# 15 exact Protocol-A (q=2) batch-end checkpoints (~every 5 experiments from 10 to 80)
CHECKPOINTS = (10, 16, 20, 26, 30, 36, 40, 46, 50, 56, 60, 66, 70, 76, 80)
PROFILE_CHECKPOINTS = (20, 40, 60, 80)
BUDGET = 80
BATCH_SIZE = 2


def load_suzuki_locked():
    df = pd.read_csv(SUZUKI_DIR / "suzuki_HTE.csv")
    missing = df["missing_data"].eq("yes")
    df.loc[missing, "mp_yield"] = 0.0

    levels, blocks = [], []
    for f in SUZUKI_FACTORS:
        df[f] = df[f].astype(str)
        levs = sorted(df[f].unique())
        levels.append(levs)
        tab = pd.read_csv(SUZUKI_DIR / "descriptors" / SUZUKI_DESC_FILES[f], index_col=0)
        tab.index = tab.index.astype(str)
        tab = tab.loc[levs]
        blocks.append(standardize_descriptor_table(tab))

    full_idx = pd.MultiIndex.from_product(levels, names=list(SUZUKI_FACTORS))
    df_s = df.set_index(list(SUZUKI_FACTORS)).reindex(full_idx).reset_index()
    assert len(df_s) == 4608 and df_s["mp_yield"].notna().all()
    y_yield = df_s["mp_yield"].to_numpy(dtype=np.float64)
    codes = np.column_stack(
        [pd.Categorical(df_s[f], categories=levs).codes.astype(np.int64) for f, levs in zip(SUZUKI_FACTORS, levels)]
    )
    shape = tuple(len(b) for b in blocks)

    # Align locked Protocol A initial starts (seeds 1..50) from inputs/hte/Suzuki/initial_ids.json
    cand = pd.read_csv(SUZUKI_INPUT_DIR / "candidates.csv").set_index("candidate_id")
    init_json = json.loads((SUZUKI_INPUT_DIR / "initial_ids.json").read_text())
    key_to_grid = {
        tuple(str(df_s.at[i, f]) for f in SUZUKI_FACTORS): i
        for i in range(len(df_s))
    }
    starts = {}
    for s in range(1, N_SEEDS + 1):
        raw_ids = init_json[str(s)]["A"]
        mapped = []
        for cid in raw_ids:
            row = cand.loc[int(cid)]
            key = tuple(str(row[f]) for f in SUZUKI_FACTORS)
            mapped.append(key_to_grid[key])
        assert len(mapped) == 2 and len(set(mapped)) == 2
        starts[s] = mapped

    return dict(
        factors=SUZUKI_FACTORS,
        levels=levels,
        blocks=blocks,
        codes=codes,
        y_yield=y_yield,
        shape=shape,
        starts=starts,
    )


def build_complete_ofat(
    codes: np.ndarray,
    shape: tuple[int, ...],
    y_all: np.ndarray,
    start_ids: list[int],
    seed: int,
    max_n: int,
) -> list[int]:
    rng = np.random.default_rng(26000 + seed)
    d = len(shape)
    visited = list(start_ids)
    visited_set = set(visited)
    anchor_id = visited[int(np.argmax(y_all[visited]))]
    cur = codes[anchor_id].copy()

    def add(c):
        fid = int(np.ravel_multi_index(c, shape))
        if fid not in visited_set:
            visited_set.add(fid)
            visited.append(fid)
        return fid

    while len(visited) < max_n:
        order = rng.permutation(d)
        improved = False
        for j in order:
            best_lv = int(cur[j])
            best_y = float(y_all[int(np.ravel_multi_index(cur, shape))])
            lvs = rng.permutation(shape[j])
            for lv in lvs:
                if len(visited) >= max_n:
                    break
                cand = cur.copy()
                cand[j] = int(lv)
                fid = add(cand)
                if float(y_all[fid]) > best_y + 1e-12:
                    best_y = float(y_all[fid])
                    best_lv = int(lv)
                    improved = True
            cur[j] = best_lv
            if len(visited) >= max_n:
                break
        if not improved and len(visited) < max_n:
            rem = [i for i in range(len(y_all)) if i not in visited_set]
            new_id = int(rng.choice(rem))
            visited.append(new_id)
            visited_set.add(new_id)
            cur = codes[new_id].copy()
    return visited[:max_n]


def run_suzuki_seed(seed: int):
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    with threadpool_limits(limits=1):
        ds = load_suzuki_locked()
        blocks, codes, shape, factors = ds["blocks"], ds["codes"], ds["shape"], ds["factors"]
        y_yield = ds["y_yield"]
        dims = [b.shape[1] for b in blocks]
        geom = LibraryGeometry.from_codes(blocks, codes)
        n_total = len(y_yield)
        X_all = np.column_stack([blocks[j][codes[:, j]] for j in range(len(blocks))])
        start_ids = ds["starts"][seed]

        gt_y = exact_fanova_tensor(y_yield.reshape(shape), max_order=2)
        _, gt_y_main, _ = exact_fanova_effects_12(y_yield.reshape(shape))

        d = len(blocks)
        k1 = [(j,) for j in range(d)]
        k2 = list(combinations(range(d), 2))
        k12 = k1 + k2
        top_pair_true = max(k2, key=lambda p: gt_y[p])  # (0, 2) = reactant1|ligand

        def marg(vd):
            s = np.zeros(d)
            for k, v in vd.items():
                for j in k:
                    s[j] += v / len(k)
            return s

        def score_grid(pred_grid: np.ndarray, gt_dict: dict, gt_main, sel_ids: list[int], y_true: np.ndarray):
            vd = exact_fanova_tensor(pred_grid, max_order=2)
            _, m_est, _ = exact_fanova_effects_12(pred_grid)
            o1_gt = np.array([gt_dict[x] for x in k1], dtype=np.float64)
            o1_e = np.array([vd[x] for x in k1], dtype=np.float64)
            o2_gt = np.array([gt_dict[x] for x in k2], dtype=np.float64)
            o2_e = np.array([vd[x] for x in k2], dtype=np.float64)
            o12_gt = np.array([gt_dict[x] for x in k12], dtype=np.float64)
            o12_e = np.array([vd[x] for x in k12], dtype=np.float64)

            top1 = float(k2[int(np.argmax(o2_e))] == top_pair_true)
            top3_gt = set(sorted(k2, key=lambda p: gt_dict[p], reverse=True)[:3])
            top3_e = set(sorted(k2, key=lambda p: vd[p], reverse=True)[:3])
            top3_ov = len(top3_gt & top3_e) / 3.0

            w1 = o1_gt / max(1e-12, float(o1_gt.sum()))
            comp_rho = float(sum(w1[j] * safe_spearman(gt_main[j], m_est[j]) for j in range(d)))
            ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
            r2 = 1.0 - float(np.sum((y_true - pred_grid.ravel()) ** 2)) / ss_tot
            sub = eval_complete_local_substitution(y_true, pred_grid.ravel(), codes, shape, sel_ids, tol_frac=0.05)

            tot_e = max(1e-12, float(o12_e.sum()))
            marg_e = marg(vd)
            return (
                dict(
                    marg_rho=safe_spearman(marg(gt_dict), marg_e),
                    o1_rho=safe_spearman(o1_gt, o1_e),
                    o2_rho=safe_spearman(o2_gt, o2_e),
                    o12_rho=safe_spearman(o12_gt, o12_e),
                    top1_pair=top1,
                    top3_overlap=top3_ov,
                    comp_main_rho=comp_rho,
                    o1_share=float(o1_e.sum() / tot_e),
                    o2_share=float(o2_e.sum() / tot_e),
                    full_r2=r2,
                    best_y=float(y_true[sel_ids].max()),
                    **sub,
                ),
                {factors[j]: float(marg_e[j] / tot_e) for j in range(d)},
                {factors[j]: float(o1_e[j] / tot_e) for j in range(d)},
                {f"{factors[p[0]]}|{factors[p[1]]}": float(o2_e[i] / tot_e) for i, p in enumerate(k2)},
            )

        rem_rand = [i for i in range(n_total) if i not in set(start_ids)]
        rand_seq = start_ids + np.random.default_rng(36000 + seed).choice(rem_rand, size=BUDGET - 2, replace=False).tolist()
        ofat_seq = build_complete_ofat(codes, shape, y_yield, start_ids, seed, BUDGET)

        sel_bo = start_ids[:]
        hstate = None
        metric_rows, factor_rows, o1_rows, pair_rows = [], [], [], []

        def record(n_cur, method, m_dict, fm_dict, f1_dict, p_dict, alpha2=np.nan):
            metric_rows.append(dict(seed=seed, n=n_cur, method=method, alpha2=alpha2, **m_dict))
            if n_cur in PROFILE_CHECKPOINTS:
                for f, v in fm_dict.items():
                    factor_rows.append(dict(seed=seed, n=n_cur, method=method, factor=f, share=v))
                for f, v in f1_dict.items():
                    o1_rows.append(dict(seed=seed, n=n_cur, method=method, factor=f, share=v))
                for p, v in p_dict.items():
                    pair_rows.append(dict(seed=seed, n=n_cur, method=method, pair=p, share=v))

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

            if n_cur in CHECKPOINTS:
                rng_state = torch.get_rng_state()
                # 1. SynBO_HCGP (unmodified BO surrogate)
                ana_bo = hcgp_analytical_decomposition(hc_bo, blocks)
                pz_hc = reconstruct_hcgp_grid_z(hc_bo, ana_bo, shape, codes[0], X_all[0])
                pr_hc = safe_inverse_yeo_johnson(stdz_bo, pz_hc, float(y_yield.min()), float(y_yield.max()))
                m_hc, fm_hc, f1_hc, p_hc = score_grid(pr_hc, gt_y, gt_y_main, sel_bo, y_yield)
                record(n_cur, "SynBO_HCGP", m_hc, fm_hc, f1_hc, p_hc, float(ana_bo["alpha"][1]))

                # 2. SynBO_std on identical BO trajectory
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
                    with torch.no_grad():
                        p_std_z = std_gp.model.posterior(torch.as_tensor(X_all, dtype=torch.double)).mean.squeeze(-1).numpy()
                    pr_std = safe_inverse_yeo_johnson(stdz_bo, p_std_z.reshape(shape), float(y_yield.min()), float(y_yield.max()))
                else:
                    pr_std = np.full(shape, float(np.mean(y_yield[sel_bo])))
                m_std, fm_std, f1_std, p_std = score_grid(pr_std, gt_y, gt_y_main, sel_bo, y_yield)
                record(n_cur, "SynBO_std", m_std, fm_std, f1_std, p_std)

                # 3. RF on identical BO trajectory
                rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed)
                rf.fit(X_all[sel_bo], y_yield[sel_bo])
                pr_rf = rf.predict(X_all).reshape(shape)
                m_rf, fm_rf, f1_rf, p_rf = score_grid(pr_rf, gt_y, gt_y_main, sel_bo, y_yield)
                record(n_cur, "RF", m_rf, fm_rf, f1_rf, p_rf)

                # 4 & 5. Random & OFAT with same unmodified HCGP
                for sname, sids in (("Random_HCGP", rand_seq[:n_cur]), ("OFAT_HCGP", ofat_seq[:n_cur])):
                    st_s = OutcomeStandardizer()
                    yz_s = st_s.fit_transform(y_yield[sids])
                    hc_s = HCGPSurrogateModel(num_dims=sum(dims), device="cpu", descriptor_dims=dims, max_order=2)
                    hc_s._geometry = geom
                    torch.manual_seed(seed * 1000 + n_cur)
                    hc_s.fit(torch.as_tensor(X_all[sids], dtype=torch.double), torch.as_tensor(yz_s[:, None], dtype=torch.double))
                    ana_s = hcgp_analytical_decomposition(hc_s, blocks)
                    pz_s = reconstruct_hcgp_grid_z(hc_s, ana_s, shape, codes[0], X_all[0])
                    pr_s = safe_inverse_yeo_johnson(st_s, pz_s, float(y_yield.min()), float(y_yield.max()))
                    m_s, fm_s, f1_s, p_s = score_grid(pr_s, gt_y, gt_y_main, sids, y_yield)
                    record(n_cur, sname, m_s, fm_s, f1_s, p_s, float(ana_s["alpha"][1]))
                torch.set_rng_state(rng_state)

            if n_cur >= BUDGET:
                break

            remain = remaining_candidates(n_total, sel_bo, seed)
            with torch.no_grad():
                cache = FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, torch.device("cpu"))
                sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed + n_cur)
                acq = EIAcquisitionFunction(cache, sampler, y_tr, torch.device("cpu"))
                best, _ = acq.optimize_acqf_discrete(
                    BATCH_SIZE,
                    torch.as_tensor(remain[:, None], dtype=torch.double),
                    max_batch_size=2048,
                )
            sel_bo.extend(best.flatten().long().tolist())

        return metric_rows, factor_rows, o1_rows, pair_rows


def main():
    OUT_SUZUKI.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ds = load_suzuki_locked()
    gt = exact_fanova_tensor(ds["y_yield"].reshape(ds["shape"]), max_order=2)
    tot_var = float(np.var(ds["y_yield"]))
    tot_12 = sum(gt.values())
    rows = []
    for k, v in gt.items():
        rows.append(
            dict(
                order=len(k),
                term="|".join(SUZUKI_FACTORS[i] for i in k),
                var_fraction_total=v / tot_var,
                var_fraction_12=v / tot_12,
            )
        )
    pd.DataFrame(rows).sort_values(["order", "var_fraction_total"], ascending=[True, False]).to_csv(
        OUT_SUZUKI / "reference_yield.csv", index=False
    )

    m_all, fm_all, f1_all, p_all = [], [], [], []
    with ProcessPoolExecutor(max_workers=25, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_suzuki_seed, s) for s in range(1, N_SEEDS + 1)]
        for fut in as_completed(futs):
            mr, fmr, f1r, pr = fut.result()
            m_all.extend(mr)
            fm_all.extend(fmr)
            f1_all.extend(f1r)
            p_all.extend(pr)

    df_m = pd.DataFrame(m_all).sort_values(["n", "method", "seed"]).reset_index(drop=True)
    df_fm = pd.DataFrame(fm_all).sort_values(["n", "method", "factor", "seed"]).reset_index(drop=True)
    df_f1 = pd.DataFrame(f1_all).sort_values(["n", "method", "factor", "seed"]).reset_index(drop=True)
    df_p = pd.DataFrame(p_all).sort_values(["n", "method", "pair", "seed"]).reset_index(drop=True)

    df_m.to_csv(OUT_SUZUKI / "runs_metrics.csv.gz", index=False)
    df_fm.to_csv(OUT_SUZUKI / "runs_factors_marginal.csv.gz", index=False)
    df_f1.to_csv(OUT_SUZUKI / "runs_factors.csv.gz", index=False)
    df_p.to_csv(OUT_SUZUKI / "runs_pairs.csv.gz", index=False)

    summary_cols = [
        "marg_rho",
        "o1_rho",
        "o2_rho",
        "o12_rho",
        "top1_pair",
        "top3_overlap",
        "comp_main_rho",
        "o1_share",
        "o2_share",
        "full_r2",
        "sub_rho",
        "sub_mae",
        "best_y",
    ]
    df_sum = df_m.groupby(["n", "method"])[summary_cols].agg(["mean", "std"])
    df_sum.columns = [f"{c}_{s}" for c, s in df_sum.columns]
    df_sum = df_sum.reset_index()
    df_sum.to_csv(OUT_SUZUKI / "summary.csv", index=False)

    df_fm.groupby(["n", "method", "factor"])["share"].agg(["mean", "std"]).reset_index().to_csv(
        OUT_SUZUKI / "factor_profiles_marginal.csv", index=False
    )
    df_f1.groupby(["n", "method", "factor"])["share"].agg(["mean", "std"]).reset_index().to_csv(
        OUT_SUZUKI / "factor_profiles.csv", index=False
    )
    df_p.groupby(["n", "method", "pair"])["share"].agg(["mean", "std"]).reset_index().to_csv(
        OUT_SUZUKI / "pair_profiles.csv", index=False
    )

    comp_rows = []
    for n_cur in CHECKPOINTS:
        sub = df_m[df_m["n"] == n_cur]
        hc = sub[sub["method"] == "SynBO_HCGP"].sort_values("seed")
        for other in ("SynBO_std", "RF", "Random_HCGP", "OFAT_HCGP"):
            ot = sub[sub["method"] == other].sort_values("seed")
            for metric in ("marg_rho", "o1_rho", "o2_rho", "o12_rho", "top1_pair", "top3_overlap", "comp_main_rho", "full_r2", "sub_rho", "sub_mae"):
                x = hc[metric].to_numpy(dtype=np.float64)
                y = ot[metric].to_numpy(dtype=np.float64)
                comp_rows.append(
                    dict(
                        n=n_cur,
                        comparator=other,
                        metric=metric,
                        synbo_mean=float(np.mean(x)),
                        other_mean=float(np.mean(y)),
                        mean_diff=float(np.mean(x - y)),
                        p_raw=raw_wilcoxon_p(x, y),
                    )
                )
    pd.DataFrame(comp_rows).to_csv(OUT_SUZUKI / "paired_wilcoxon.csv", index=False)

    meta = dict(
        dataset="suzuki_HTE.csv (4,608 complete factorial, locked Shields-Doyle DFT + 2 blank indicators)",
        n_rows=4608,
        factors=list(SUZUKI_FACTORS),
        levels={f: len(l) for f, l in zip(SUZUKI_FACTORS, ds["levels"])},
        block_dims=[int(b.shape[1]) for b in ds["blocks"]],
        n_seeds=N_SEEDS,
        checkpoints=list(CHECKPOINTS),
        budget=BUDGET,
        batch_size=BATCH_SIZE,
        elapsed_sec=time.perf_counter() - t0,
    )
    (OUT_SUZUKI / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"\n=== Suzuki 50-seed COMPLETE in {meta['elapsed_sec']:.1f}s ===")
    print(df_m.groupby(["n", "method"])[["marg_rho", "o1_rho", "o2_rho", "o12_rho", "top1_pair", "top3_overlap", "comp_main_rho", "sub_rho", "sub_mae", "full_r2"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
