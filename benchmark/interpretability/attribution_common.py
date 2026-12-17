"""Shared exact attribution utilities for current locked SynBO (HCGP, R=2, d_rms, Yeo-Johnson).

Implements:
1) Exact full-space tensor fANOVA (for complete factorial libraries such as CHA).
2) Exact closed-form analytical posterior decomposition of unmodified R=2 HCGP
   (main effects g_j, pairwise effects g_{j,l}, latent variances V_T, epistemic variances U_T).
3) Safe inverse Yeo-Johnson mapping back to physical objective scale.
4) Exact zero-imputation Controlled-Context Sobol Total-Effect Variance and
   Controlled 2x2 Non-Additivity Interaction Energy for incomplete real-world HTE libraries
   (such as the complete 29,572-reaction C-N coupling dataset).
5) Local unseen single-factor reagent substitution evaluation around the best observed condition.
"""
from __future__ import annotations

from itertools import combinations
from math import comb
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, spearmanr
from sklearn.preprocessing import StandardScaler
import torch

from synbo.algorithm.outcome import OutcomeStandardizer
from synbo.algorithm.sg_model import HCGPSurrogateModel


def standardize_descriptor_table(tab: pd.DataFrame) -> np.ndarray:
    """Keep binary 0/1 columns raw; Z-score continuous numeric finite non-constant columns."""
    cols = [
        c
        for c in tab.columns
        if pd.api.types.is_numeric_dtype(tab[c])
        and np.isfinite(tab[c].to_numpy(dtype=np.float64)).all()
        and tab[c].nunique() > 1
    ]
    arr = tab[cols].to_numpy(dtype=np.float64)
    out_cols = []
    for ci in range(arr.shape[1]):
        col = arr[:, ci]
        uniq = np.unique(col)
        if len(uniq) == 2 and np.allclose(uniq, [0.0, 1.0]):
            out_cols.append(col)
        else:
            out_cols.append(StandardScaler().fit_transform(col[:, None]).ravel())
    return np.ascontiguousarray(np.column_stack(out_cols))


def exact_fanova_tensor(arr: np.ndarray, max_order: int = 2) -> dict[tuple[int, ...], float]:
    """Exact orthogonal fANOVA variances under uniform product measure up to max_order."""
    d = arr.ndim
    means = {}
    for r in range(d + 1):
        for subset in combinations(range(d), r):
            axes = tuple(i for i in range(d) if i not in subset)
            means[subset] = arr.mean(axis=axes, keepdims=True) if axes else arr
    effects = {}
    variances = {}
    for r in range(max_order + 1):
        for subset in combinations(range(d), r):
            eff = means[subset].copy()
            for r2 in range(r):
                for sub2 in combinations(subset, r2):
                    eff = eff - effects[sub2]
            effects[subset] = eff
            if r > 0:
                variances[subset] = float(np.mean(eff**2))
    return variances


def exact_fanova_effects_12(arr: np.ndarray):
    """Return exact grand mean, 1D centered main-effect arrays, and 2D centered pair arrays."""
    d = arr.ndim
    grand = float(arr.mean())
    main = {}
    for j in range(d):
        axes = tuple(i for i in range(d) if i != j)
        main[j] = arr.mean(axis=axes) - grand
    pair = {}
    for j, l in combinations(range(d), 2):
        axes = tuple(i for i in range(d) if i not in (j, l))
        m2 = arr.mean(axis=axes) - grand
        pair[(j, l)] = m2 - main[j][:, None] - main[l][None, :]
    return grand, main, pair


def hcgp_analytical_decomposition(surrogate: HCGPSurrogateModel, blocks: Sequence[np.ndarray]) -> dict:
    """Exact closed-form fANOVA & epistemic uncertainty decomposition of unmodified HCGP.

    Operates strictly on the d small (n_j x N) block cross-covariance matrices; never enumerates
    the exponential product grid.
    """
    t0 = time.perf_counter()
    model = surrogate.model
    kernel = model.covar_module.base_kernel
    x = model.train_inputs[0]
    d = len(blocks)
    max_order = int(kernel.max_order)
    n_train = x.shape[0]

    with torch.no_grad():
        ky = (
            model.covar_module(x, x).to_dense()
            + model.likelihood.noise.reshape(()) * torch.eye(n_train, dtype=x.dtype, device=x.device)
        )
        chol = torch.linalg.cholesky(ky)
        ky_inv = torch.cholesky_inverse(chol).cpu().numpy()
        amp = float(model.covar_module.outputscale)
        mu0 = model.mean_module(x)
        resid = (model.train_targets - mu0)[:, None]
        w_raw = torch.cholesky_solve(resid, chol).squeeze(-1).cpu().numpy()
        beta = amp * w_raw

        if hasattr(model, "outcome_transform") and hasattr(model.outcome_transform, "stdvs"):
            scale = float(model.outcome_transform.stdvs.reshape(-1)[0])
        else:
            scale = 1.0
        scale2 = scale**2

        alpha = kernel.order_masses.detach().cpu().numpy()
        terms = []
        for order in range(1, max_order + 1):
            w_order = float(alpha[order - 1]) / comb(d, order)
            for subset in combinations(range(d), order):
                terms.append((subset, w_order))

        u_bar = []
        u_tilde = []
        g_tilde = []
        c_prior = []
        v_prior = []

        start = 0
        for j, block in enumerate(blocks):
            dim = block.shape[1]
            q_local = torch.as_tensor(block, dtype=x.dtype, device=x.device)
            x_local = x[:, start : start + dim]
            comp = kernel.component_kernels[j]
            cross = comp.forward(q_local, x_local).to_dense().cpu().numpy()
            gram = comp.forward(q_local, q_local).to_dense().cpu().numpy()
            ubar = cross.mean(axis=0)
            utilde = cross - ubar[None, :]
            u_bar.append(ubar)
            u_tilde.append(utilde)
            g_tilde.append((utilde.T @ utilde) / len(block))
            gm = float(gram.mean())
            c_prior.append(gm)
            v_prior.append(max(0.0, float(np.diag(gram).mean()) - gm))
            start += dim

    post_mean_var = {}
    post_unc_var = {}
    post_exp_var = {}
    prior_cov_var = {}
    main_effects = {}
    pair_effects = {}

    for r in range(1, max_order + 1):
        for subset in combinations(range(d), r):
            coeff = np.zeros(n_train, dtype=np.float64)
            prior_m = 0.0
            for raw_s, eta in terms:
                if set(subset).issubset(raw_s):
                    c_vec = np.full(n_train, eta, dtype=np.float64)
                    pm = eta
                    for j in raw_s:
                        if j in subset:
                            pm *= v_prior[j]
                        else:
                            c_vec *= u_bar[j]
                            pm *= c_prior[j]
                    coeff += c_vec
                    prior_m += pm

            gamma = (beta * coeff) * scale
            gram_mat = np.outer(coeff, coeff)
            for j in subset:
                gram_mat *= g_tilde[j]
            v_mean = max(0.0, float(beta @ gram_mat @ beta) * scale2)
            p_mass = prior_m * amp * scale2
            v_unc = max(0.0, p_mass - (amp**2) * scale2 * float(np.sum(ky_inv * gram_mat)))

            post_mean_var[subset] = v_mean
            post_unc_var[subset] = v_unc
            post_exp_var[subset] = v_mean + v_unc
            prior_cov_var[subset] = p_mass

            if r == 1:
                main_effects[subset[0]] = u_tilde[subset[0]] @ gamma
            elif r == 2:
                j, l = subset
                pair_effects[(j, l)] = (u_tilde[j] * gamma[None, :]) @ u_tilde[l].T

    return dict(
        post_mean_var=post_mean_var,
        post_unc_var=post_unc_var,
        post_exp_var=post_exp_var,
        prior_cov_var=prior_cov_var,
        main_effects=main_effects,
        pair_effects=pair_effects,
        alpha=alpha,
        elapsed_sec=time.perf_counter() - t0,
    )


def reconstruct_hcgp_grid_z(
    hc: HCGPSurrogateModel,
    ana: dict,
    shape: tuple[int, ...],
    row0_code: Sequence[int],
    row0_desc: np.ndarray,
) -> np.ndarray:
    """Reconstruct the exact full-grid HCGP latent posterior mean from 1D and 2D effect tables."""
    pred_z = np.zeros(shape, dtype=np.float64)
    for j in range(len(shape)):
        sl = [None] * len(shape)
        sl[j] = slice(None)
        pred_z = pred_z + ana["main_effects"][j][tuple(sl)]
    for (j, l), mat in ana["pair_effects"].items():
        sl = [None] * len(shape)
        sl[j] = slice(None)
        sl[l] = slice(None)
        pred_z = pred_z + mat[tuple(sl)]
    with torch.no_grad():
        p0 = float(hc.model.posterior(torch.as_tensor(row0_desc[None, :], dtype=torch.double)).mean.item())
    offset = p0 - pred_z[tuple(row0_code)]
    return pred_z + offset


def safe_inverse_yeo_johnson(stdz: OutcomeStandardizer, z_arr: np.ndarray, y_min: float, y_max: float) -> np.ndarray:
    """Map standardized latent predictions safely back to physical objective bounds."""
    z_flat = np.asarray(z_arr, dtype=np.float64).ravel().copy()
    tr = stdz._transformers[0]
    if hasattr(tr, "lambdas_"):
        lam = float(tr.lambdas_[0])
        mu = float(tr._scaler.mean_[0])
        sd = float(tr._scaler.scale_[0])
        w = z_flat * sd + mu
        if lam < -1e-6:
            w = np.minimum(w, (-1.0 / lam) - 1e-3)
        elif lam > 2.0 + 1e-6:
            w = np.maximum(w, (1.0 / (2.0 - lam)) + 1e-3)
        z_safe = (w - mu) / sd
    else:
        z_safe = z_flat
    raw = stdz.inverse_transform(z_safe)
    raw = np.clip(np.nan_to_num(raw, nan=y_min, posinf=y_max, neginf=y_min), y_min, y_max)
    return raw.reshape(z_arr.shape)


def precompute_incomplete_structures(codes: np.ndarray, factors: Sequence[str]):
    """Precompute exact real controlled-context groups and 2x2 interaction structures."""
    n, d = codes.shape
    df_c = pd.DataFrame(codes, columns=list(factors))
    df_c["_row"] = np.arange(n, dtype=np.int64)

    single_groups: dict[int, list[np.ndarray]] = {}
    for j, f in enumerate(factors):
        others = [c for c in factors if c != f]
        groups = []
        for _, grp in df_c.groupby(others, sort=False):
            if len(grp) >= 2:
                groups.append(grp["_row"].to_numpy(dtype=np.int64))
        single_groups[j] = groups

    pair_structs: dict[tuple[int, int], list] = {}
    pair_counts: dict[tuple[int, int], tuple[int, int]] = {}
    for j1, j2 in combinations(range(d), 2):
        f1, f2 = factors[j1], factors[j2]
        others = [c for c in factors if c not in (f1, f2)]
        ctx_list = []
        n_rect_total = 0
        for _, grp in df_c.groupby(others, sort=False):
            if len(grp) < 4:
                continue
            piv = grp.pivot(index=f1, columns=f2, values="_row")
            arr = piv.to_numpy(dtype=np.float64)
            r, c = arr.shape
            if r < 2 or c < 2:
                continue
            valid = np.isfinite(arr)
            if valid.all():
                ctx_list.append(("complete", arr.astype(np.int64)))
                n_rect_total += (r * (r - 1) // 2) * (c * (c - 1) // 2)
            else:
                pairs = []
                if r <= c:
                    for i in range(r):
                        for i2 in range(i + 1, r):
                            both = valid[i] & valid[i2]
                            m = int(both.sum())
                            if m >= 2:
                                w = m * (m - 1) // 2
                                pairs.append((arr[i, both].astype(np.int64), arr[i2, both].astype(np.int64), w))
                                n_rect_total += w
                else:
                    for k in range(c):
                        for k2 in range(k + 1, c):
                            both = valid[:, k] & valid[:, k2]
                            m = int(both.sum())
                            if m >= 2:
                                w = m * (m - 1) // 2
                                pairs.append((arr[both, k].astype(np.int64), arr[both, k2].astype(np.int64), w))
                                n_rect_total += w
                if pairs:
                    ctx_list.append(("incomplete", pairs))
        pair_structs[(j1, j2)] = ctx_list
        pair_counts[(j1, j2)] = (len(ctx_list), n_rect_total)
    return single_groups, pair_structs, pair_counts


def compute_incomplete_attribution(y: np.ndarray, single_groups: dict, pair_structs: dict):
    """Exact controlled-context Sobol total-effect variances and 2x2 non-additivity energies."""
    s_scores = {}
    for j, groups in single_groups.items():
        s_scores[j] = float(np.mean([np.var(y[idx], ddof=1) for idx in groups]))

    p_scores = {}
    for pair, ctx_list in pair_structs.items():
        if not ctx_list:
            p_scores[pair] = np.nan
            continue
        ctx_vals = []
        for kind, data in ctx_list:
            if kind == "complete":
                mat = y[data]
                r, c = mat.shape
                centered = mat - mat.mean(axis=1, keepdims=True) - mat.mean(axis=0, keepdims=True) + mat.mean()
                ctx_vals.append(float(np.sum(centered**2)) / ((r - 1) * (c - 1)))
            else:
                num, den = 0.0, 0.0
                for idx_a, idx_b, w in data:
                    diff = y[idx_a] - y[idx_b]
                    num += (float(np.var(diff, ddof=1)) / 2.0) * w
                    den += w
                ctx_vals.append(num / den)
        p_scores[pair] = float(np.mean(ctx_vals))
    return s_scores, p_scores


def eval_complete_local_substitution(
    y_all: np.ndarray,
    pred_raw: np.ndarray,
    codes: np.ndarray,
    shape: tuple[int, ...],
    selected: Sequence[int],
    tol_frac: float = 0.05,
) -> dict:
    """Evaluate unseen single-factor substitutions around the best observed condition on a full grid."""
    y_range = float(np.ptp(y_all))
    tol = tol_frac * y_range
    best_pos = selected[int(np.argmax(y_all[list(selected)]))]
    best_y = float(y_all[best_pos])
    best_code = codes[best_pos]
    selected_set = set(int(i) for i in selected)

    true_drops, pred_drops = [], []
    for j in range(len(shape)):
        for lv in range(shape[j]):
            if lv == best_code[j]:
                continue
            cand = best_code.copy()
            cand[j] = lv
            fid = int(np.ravel_multi_index(cand, shape))
            if fid in selected_set:
                continue
            true_drops.append(best_y - float(y_all[fid]))
            pred_drops.append(best_y - float(pred_raw[fid]))

    true_drops_arr = np.asarray(true_drops, dtype=np.float64)
    pred_drops_arr = np.asarray(pred_drops, dtype=np.float64)
    if len(true_drops_arr) == 0:
        return dict(sub_rho=np.nan, sub_mae=np.nan, n_rec=0, n_tp=0, n_true_ok=0)
    r = spearmanr(true_drops_arr, pred_drops_arr).statistic
    sub_rho = 0.0 if not np.isfinite(r) else float(r)
    sub_mae = float(np.mean(np.abs(true_drops_arr - pred_drops_arr))) / y_range * 100.0
    rec = pred_drops_arr <= tol
    ok = true_drops_arr <= tol
    return dict(
        sub_rho=sub_rho,
        sub_mae=sub_mae,
        n_rec=int(rec.sum()),
        n_tp=int((rec & ok).sum()),
        n_true_ok=int(ok.sum()),
    )


def safe_spearman(a, b) -> float:
    r = spearmanr(a, b).statistic
    return 0.0 if not np.isfinite(r) else float(r)


def raw_wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided conditional exact paired Wilcoxon-Pratt raw p-value (no multiple-testing adjustment).

    For binary {0, 1} indicators where all nonzero differences have identical magnitude,
    this reduces identically to the exact two-sided McNemar / binomial sign test.
    """
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return 1.0
    abs_d = np.abs(diff)
    abs_d[abs_d <= 1e-12] = 0.0
    nz_mask = abs_d > 0.0
    if not nz_mask.any():
        return 1.0
    nz = diff[nz_mask]
    if np.allclose(np.abs(nz), np.abs(nz[0])):
        return float(binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue)
    ranks2 = np.rint(2.0 * rankdata(abs_d, method="average")).astype(int)
    weights = ranks2[nz_mask]
    positive = int(weights[nz > 0].sum())
    total = int(weights.sum())
    dist = [1] + [0] * total
    occ = 0
    for w in weights:
        wi = int(w)
        for s in range(occ, -1, -1):
            dist[s + wi] += dist[s]
        occ += wi
    denom = 1 << len(weights)
    tail = min(sum(dist[: positive + 1]), sum(dist[positive:]))
    return min(1.0, 2.0 * tail / denom)
