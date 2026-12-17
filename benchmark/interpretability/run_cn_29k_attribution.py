"""Publication 50-seed zero-imputation attribution benchmark on ALL 29,572 real C-N coupling reactions.

Uses the complete experimental dataset C-N_coupling_HTE-origin.csv (Das et al. 2026) with ZERO ML imputation
and ZERO discarded reactions. Evaluates the unmodified locked SynBO surrogate (HCGP, R=2, uniform subset
weights, Z-score continuous descriptors, d_rms prior, Yeo-Johnson transform) against matched SynBO-std
and Random Forest on identical BO trajectories, plus SynBO vs Random vs OFAT acquisition comparisons.

Outputs saved to benchmark/interpretability/results/cn_29k/.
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
    compute_incomplete_attribution,
    precompute_incomplete_structures,
    raw_wilcoxon_p,
    safe_inverse_yeo_johnson,
    safe_spearman,
    standardize_descriptor_table,
)

CN_DIR = ROOT / "benchmark/datasets/C-N_coupling_HTE"
OUT_DIR = ROOT / "benchmark/interpretability/results/cn_29k"
FACTORS = ("electro", "catalyst", "ligand", "base", "solvent", "temperature")
DESC_MAP = {
    "electro": "electro.csv",
    "catalyst": "catalyst_DFT.csv",
    "ligand": "ligand_DFT.csv",
    "base": "base_DFT.csv",
    "solvent": "solvent.csv",
    "temperature": "temperature.csv",
}
N_SEEDS = 50
CHECKPOINTS = (20, 40, 60, 80, 100)
BUDGET = 100
BATCH_SIZE = 2


def load_cn_real_29k():
    df = pd.read_csv(CN_DIR / "C-N_coupling_HTE-origin.csv")
    levels, blocks = [], []
    for f in FACTORS:
        df[f] = df[f].astype(str)
        levs = sorted(df[f].unique())
        levels.append(levs)
        tab = pd.read_csv(CN_DIR / "descriptors_full" / DESC_MAP[f], index_col=0)
        tab.index = tab.index.astype(str)
        tab = tab.loc[levs]
        blocks.append(standardize_descriptor_table(tab))

    codes = np.column_stack(
        [pd.Categorical(df[f], categories=levs).codes.astype(np.int64) for f, levs in zip(FACTORS, levels)]
    )
    y = df["yield"].to_numpy(dtype=np.float64) * 100.0  # percent yield [0, 100]
    return dict(factors=FACTORS, levels=levels, blocks=blocks, codes=codes, y=y)


def build_incomplete_ofat(
    codes: np.ndarray,
    y_all: np.ndarray,
    start_ids: list[int],
    seed: int,
    max_n: int,
) -> list[int]:
    """Incomplete-library OFAT starting from the same initial pair as SynBO."""
    rng = np.random.default_rng(15000 + seed)
    n_total, d = codes.shape

    # Precompute context lookup for each factor j: tuple(other 5 codes) -> array of row ids
    lookups = []
    for j in range(d):
        other_cols = [c for c in range(d) if c != j]
        ctx_map: dict[tuple[int, ...], list[int]] = {}
        for row_i in range(n_total):
            key = tuple(int(codes[row_i, c]) for c in other_cols)
            ctx_map.setdefault(key, []).append(row_i)
        lookups.append((other_cols, ctx_map))

    visited = list(start_ids)
    visited_set = set(visited)
    anchor_id = visited[int(np.argmax(y_all[visited]))]

    while len(visited) < max_n:
        factor_order = rng.permutation(d)
        improved = False
        added_any = False
        for j in factor_order:
            other_cols, ctx_map = lookups[j]
            key = tuple(int(codes[anchor_id, c]) for c in other_cols)
            candidates = ctx_map.get(key, [])
            unvisited = [rid for rid in candidates if rid not in visited_set]
            if unvisited:
                rng.shuffle(unvisited)
                for rid in unvisited:
                    if len(visited) >= max_n:
                        break
                    visited.append(rid)
                    visited_set.add(rid)
                    added_any = True
            # Move anchor to best observed condition in this slice
            tested_in_slice = [rid for rid in candidates if rid in visited_set]
            if tested_in_slice:
                best_in_slice = tested_in_slice[int(np.argmax(y_all[tested_in_slice]))]
                if y_all[best_in_slice] > y_all[anchor_id] + 1e-12:
                    anchor_id = best_in_slice
                    improved = True
            if len(visited) >= max_n:
                break
        if (not improved or not added_any) and len(visited) < max_n:
            rem = [i for i in range(n_total) if i not in visited_set]
            new_id = int(rng.choice(rem))
            visited.append(new_id)
            visited_set.add(new_id)
            anchor_id = new_id

    return visited[:max_n]


def run_seed(args):
    seed, gpu_id = args
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    dev = torch.device(f"cuda:{gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    with threadpool_limits(limits=1):
        ds = load_cn_real_29k()
        blocks, codes, y_all = ds["blocks"], ds["codes"], ds["y"]
        dims = [b.shape[1] for b in blocks]
        geom = LibraryGeometry.from_codes(blocks, codes)
        n_total = len(y_all)
        X_all = np.column_stack([blocks[j][codes[:, j]] for j in range(len(blocks))])
        # Known physical percent-yield bounds [0, 100] (no access to held-out response extrema)
        y_min, y_max = 0.0, 100.0
        thr_05 = float(np.quantile(y_all, 0.995))

        single_groups, pair_structs, _ = precompute_incomplete_structures(codes, FACTORS)
        gt_s, gt_p = compute_incomplete_attribution(y_all, single_groups, pair_structs)
        valid_pairs = [p for p, v in gt_p.items() if np.isfinite(v)]
        gt_s_vec = np.array([gt_s[j] for j in range(len(FACTORS))], dtype=np.float64)
        gt_p_vec = np.array([gt_p[p] for p in valid_pairs], dtype=np.float64)
        top1_p_gt = valid_pairs[int(np.argmax(gt_p_vec))]
        top3_p_gt = set(valid_pairs[i] for i in np.argsort(gt_p_vec)[-3:])

        # Shared starting pair for seed
        rng_start = np.random.default_rng(20261129 + seed)
        start_ids = rng_start.choice(n_total, size=2, replace=False).tolist()

        # Nested Random sequence starting from exact same 2 points
        rem_rand = [i for i in range(n_total) if i not in set(start_ids)]
        rng_rand = np.random.default_rng(30000 + seed)
        rand_seq = start_ids + rng_rand.choice(rem_rand, size=BUDGET - 2, replace=False).tolist()

        # Nested OFAT sequence starting from exact same 2 points
        ofat_seq = build_incomplete_ofat(codes, y_all, start_ids, seed, BUDGET)

        def eval_pred(pred_y: np.ndarray, sel_ids: list[int]):
            es, ep = compute_incomplete_attribution(pred_y, single_groups, pair_structs)
            es_vec = np.array([es[j] for j in range(len(FACTORS))], dtype=np.float64)
            ep_vec = np.array([ep[p] for p in valid_pairs], dtype=np.float64)
            top1_est = valid_pairs[int(np.argmax(ep_vec))]
            top3_est = set(valid_pairs[i] for i in np.argsort(ep_vec)[-3:])
            ss_tot = float(np.sum((y_all - y_all.mean()) ** 2))
            r2 = 1.0 - float(np.sum((y_all - pred_y) ** 2)) / ss_tot
            mask_te = np.ones(n_total, dtype=bool)
            mask_te[sel_ids] = False
            heldout_rho = safe_spearman(y_all[mask_te], pred_y[mask_te])
            es_norm = es_vec / max(1e-12, float(es_vec.sum()))
            ep_norm = ep_vec / max(1e-12, float(ep_vec.sum()))
            return (
                dict(
                    factor_rho=safe_spearman(gt_s_vec, es_vec),
                    pair_rho=safe_spearman(gt_p_vec, ep_vec),
                    top1_pair=float(top1_est == top1_p_gt),
                    top3_overlap=len(top3_est & top3_p_gt) / 3.0,
                    full_r2=r2,
                    heldout_rho=heldout_rho,
                    best_y=float(y_all[sel_ids].max()),
                    nonzero_frac=float((y_all[sel_ids] > 0).mean()),
                ),
                es_norm,
                ep_norm,
            )

        def fit_eval_hcgp_on(sel_ids: list[int], hc_existing=None, stdz_existing=None):
            if hc_existing is None:
                stdz = OutcomeStandardizer()
                yz = stdz.fit_transform(y_all[sel_ids])
                hc = HCGPSurrogateModel(num_dims=sum(dims), device="cpu", descriptor_dims=dims, max_order=2)
                hc._geometry = geom
                torch.manual_seed(seed * 1000 + len(sel_ids))
                hc.fit(torch.as_tensor(X_all[sel_ids], dtype=torch.double), torch.as_tensor(yz[:, None], dtype=torch.double))
            else:
                hc, stdz = hc_existing, stdz_existing
            with torch.no_grad():
                cache = FiniteHCPosterior(hc.model, codes, blocks, sel_ids, dev)
                pz = cache.marginals.cpu().numpy()
            pr = safe_inverse_yeo_johnson(stdz, pz, y_min, y_max)
            return eval_pred(pr, sel_ids), float(hc.model.covar_module.base_kernel.order_masses[1].item())

        sel_bo = start_ids[:]
        hstate = None
        metric_rows = []
        factor_rows = []
        pair_rows = []

        def record(n_cur, method, metrics, es_norm, ep_norm, alpha2=np.nan):
            metric_rows.append(dict(seed=seed, n=n_cur, method=method, alpha2=alpha2, **metrics))
            if n_cur in (40, 80, 100):
                for j, f in enumerate(FACTORS):
                    factor_rows.append(dict(seed=seed, n=n_cur, method=method, factor=f, score=float(es_norm[j])))
                for idx_p, p in enumerate(valid_pairs):
                    pair_rows.append(
                        dict(
                            seed=seed,
                            n=n_cur,
                            method=method,
                            pair=f"{FACTORS[p[0]]}|{FACTORS[p[1]]}",
                            score=float(ep_norm[idx_p]),
                        )
                    )

        # Attainment tracker (capped at 100, full batch end)
        def first_hit_capped(seq, batch_size=2):
            for end in range(batch_size, len(seq) + 1, batch_size):
                if float(y_all[seq[:end]].max()) >= thr_05:
                    return end, 1
            return BUDGET, 0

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

            if n_cur in CHECKPOINTS:
                # 1. SynBO_HCGP (unmodified BO surrogate)
                (m_hc, es_hc, ep_hc), a2_hc = fit_eval_hcgp_on(sel_bo, hc_bo, stdz_bo)
                record(n_cur, "SynBO_HCGP", m_hc, es_hc, ep_hc, a2_hc)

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
                    m_eval = std_gp.model.to(dev)
                    p_std_z = np.empty(n_total, dtype=np.float64)
                    with torch.no_grad():
                        for b0 in range(0, n_total, 4096):
                            b1 = min(b0 + 4096, n_total)
                            p_std_z[b0:b1] = (
                                m_eval.posterior(torch.as_tensor(X_all[b0:b1], dtype=torch.double, device=dev))
                                .mean.squeeze(-1)
                                .cpu()
                                .numpy()
                            )
                    pred_std = safe_inverse_yeo_johnson(stdz_bo, p_std_z, y_min, y_max)
                else:
                    pred_std = np.full(n_total, float(np.mean(y_all[sel_bo])))
                m_std, es_std, ep_std = eval_pred(pred_std, sel_bo)
                record(n_cur, "SynBO_std", m_std, es_std, ep_std)

                # 3. RF on identical BO trajectory
                rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed)
                rf.fit(X_all[sel_bo], y_all[sel_bo])
                pred_rf = rf.predict(X_all)
                m_rf, es_rf, ep_rf = eval_pred(pred_rf, sel_bo)
                record(n_cur, "RF", m_rf, es_rf, ep_rf)

                # 4. Random + HCGP
                (m_rnd, es_rnd, ep_rnd), a2_rnd = fit_eval_hcgp_on(rand_seq[:n_cur])
                record(n_cur, "Random_HCGP", m_rnd, es_rnd, ep_rnd, a2_rnd)

                # 5. OFAT + HCGP
                (m_of, es_of, ep_of), a2_of = fit_eval_hcgp_on(ofat_seq[:n_cur])
                record(n_cur, "OFAT_HCGP", m_of, es_of, ep_of, a2_of)

            if n_cur >= BUDGET:
                break

            remain = remaining_candidates(n_total, sel_bo, seed)
            with torch.no_grad():
                cache = FiniteHCPosterior(hc_bo.model, codes, blocks, sel_bo, dev)
                sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed + n_cur)
                acq = EIAcquisitionFunction(cache, sampler, y_tr.to(dev), dev)
                best, _ = acq.optimize_acqf_discrete(
                    BATCH_SIZE,
                    torch.as_tensor(remain[:, None], dtype=torch.double, device=dev),
                    max_batch_size=4096,
                )
            sel_bo.extend(best.flatten().long().cpu().tolist())

        bo_exp, bo_hit = first_hit_capped(sel_bo, BATCH_SIZE)
        rnd_exp, rnd_hit = first_hit_capped(rand_seq, BATCH_SIZE)
        of_exp, of_hit = first_hit_capped(ofat_seq, BATCH_SIZE)
        att_rows = [
            dict(seed=seed, strategy="SynBO", capped_experiments=bo_exp, hit=bo_hit, best_y=float(y_all[sel_bo].max())),
            dict(seed=seed, strategy="Random", capped_experiments=rnd_exp, hit=rnd_hit, best_y=float(y_all[rand_seq].max())),
            dict(seed=seed, strategy="OFAT", capped_experiments=of_exp, hit=of_hit, best_y=float(y_all[ofat_seq].max())),
        ]
        print(f"[CN-29k] seed {seed:02d} done (BO hit={bo_hit} @{bo_exp}, best={y_all[sel_bo].max():.1f}%)", flush=True)
        return metric_rows, factor_rows, pair_rows, att_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Save exact zero-imputation ground-truth reference tables
    ds = load_cn_real_29k()
    single_groups, pair_structs, pair_counts = precompute_incomplete_structures(ds["codes"], FACTORS)
    gt_s, gt_p = compute_incomplete_attribution(ds["y"], single_groups, pair_structs)

    s_total = sum(gt_s.values())
    ref_factors = pd.DataFrame(
        [
            dict(
                factor=f,
                n_levels=len(ds["levels"][j]),
                n_contexts=len(single_groups[j]),
                total_rows_covered=int(sum(len(g) for g in single_groups[j])),
                raw_sobol_total_var=gt_s[j],
                norm_importance=gt_s[j] / s_total,
            )
            for j, f in enumerate(FACTORS)
        ]
    ).sort_values("norm_importance", ascending=False)
    ref_factors.to_csv(OUT_DIR / "reference_factors.csv", index=False)

    p_valid_sum = sum(v for v in gt_p.values() if np.isfinite(v))
    ref_pairs = pd.DataFrame(
        [
            dict(
                pair=f"{FACTORS[p[0]]}|{FACTORS[p[1]]}",
                factor_1=FACTORS[p[0]],
                factor_2=FACTORS[p[1]],
                n_contexts=pair_counts[p][0],
                n_2x2_rectangles=pair_counts[p][1],
                raw_2x2_energy=gt_p[p],
                norm_importance=(gt_p[p] / p_valid_sum) if np.isfinite(gt_p[p]) else np.nan,
            )
            for p in combinations(range(len(FACTORS)), 2)
        ]
    ).sort_values("norm_importance", ascending=False)
    ref_pairs.to_csv(OUT_DIR / "reference_pairs.csv", index=False)

    m_all, f_all, p_all, a_all = [], [], [], []
    jobs = [(s, (s - 1) % 4) for s in range(1, N_SEEDS + 1)]
    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_seed, j) for j in jobs]
        for fut in as_completed(futs):
            mr, fr, pr, ar = fut.result()
            m_all.extend(mr)
            f_all.extend(fr)
            p_all.extend(pr)
            a_all.extend(ar)

    df_m = pd.DataFrame(m_all).sort_values(["n", "method", "seed"]).reset_index(drop=True)
    df_f = pd.DataFrame(f_all).sort_values(["n", "method", "factor", "seed"]).reset_index(drop=True)
    df_p = pd.DataFrame(p_all).sort_values(["n", "method", "pair", "seed"]).reset_index(drop=True)
    df_a = pd.DataFrame(a_all).sort_values(["strategy", "seed"]).reset_index(drop=True)

    df_m.to_csv(OUT_DIR / "runs_metrics.csv.gz", index=False)
    df_f.to_csv(OUT_DIR / "runs_factors.csv.gz", index=False)
    df_p.to_csv(OUT_DIR / "runs_pairs.csv.gz", index=False)
    df_a.to_csv(OUT_DIR / "attainment_runs.csv", index=False)

    # Summary table (means & SDs, NO 95% CI, raw paired Wilcoxon p-values)
    summary_cols = ["factor_rho", "pair_rho", "top1_pair", "top3_overlap", "full_r2", "heldout_rho", "best_y", "nonzero_frac"]
    df_sum = df_m.groupby(["n", "method"])[summary_cols].agg(["mean", "std"])
    df_sum.columns = [f"{c}_{s}" for c, s in df_sum.columns]
    df_sum = df_sum.reset_index()
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False)

    # Mean factor & pair profiles
    df_f.groupby(["n", "method", "factor"])["score"].agg(["mean", "std"]).reset_index().to_csv(
        OUT_DIR / "factor_profiles.csv", index=False
    )
    df_p.groupby(["n", "method", "pair"])["score"].agg(["mean", "std"]).reset_index().to_csv(
        OUT_DIR / "pair_profiles.csv", index=False
    )

    # Paired raw Wilcoxon comparisons vs SynBO_HCGP
    comp_rows = []
    for n_cur in CHECKPOINTS:
        sub = df_m[df_m["n"] == n_cur]
        hc = sub[sub["method"] == "SynBO_HCGP"].sort_values("seed")
        for other in ("SynBO_std", "RF", "Random_HCGP", "OFAT_HCGP"):
            ot = sub[sub["method"] == other].sort_values("seed")
            for metric in ("factor_rho", "pair_rho", "top1_pair", "top3_overlap", "full_r2", "heldout_rho"):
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
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT_DIR / "paired_wilcoxon.csv", index=False)

    # Attainment summary
    att_sum = df_a.groupby("strategy").agg(
        mean_experiments=("capped_experiments", "mean"),
        median_experiments=("capped_experiments", "median"),
        hits=("hit", "sum"),
        n_seeds=("hit", "count"),
        mean_best_y=("best_y", "mean"),
    ).reset_index()
    att_sum.to_csv(OUT_DIR / "attainment_summary.csv", index=False)

    meta = dict(
        dataset="C-N_coupling_HTE-origin.csv (100% real, zero imputation)",
        n_rows=len(ds["y"]),
        factors=list(FACTORS),
        levels={f: len(ds["levels"][j]) for j, f in enumerate(FACTORS)},
        block_dims=[int(b.shape[1]) for b in ds["blocks"]],
        n_seeds=N_SEEDS,
        checkpoints=list(CHECKPOINTS),
        budget=BUDGET,
        batch_size=BATCH_SIZE,
        top_05_threshold_pct=float(np.quantile(ds["y"], 0.995)),
        elapsed_sec=time.perf_counter() - t0,
    )
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\n=== C-N 29k 50-seed COMPLETE in {meta['elapsed_sec']:.1f}s ===")
    print(df_m.groupby(["n", "method"])[["factor_rho", "pair_rho", "top1_pair", "top3_overlap", "heldout_rho", "best_y"]].mean().round(3).to_string())
    print("\nAttainment (top 0.5% real yield >= {:.2f}%):".format(meta["top_05_threshold_pct"]))
    print(att_sum.to_string(index=False))


if __name__ == "__main__":
    main()
