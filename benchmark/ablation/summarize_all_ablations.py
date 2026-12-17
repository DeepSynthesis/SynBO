"""Compile all locked (d_rms + Yeo-Johnson) ablation CSV tables with exact paired Wilcoxon-Pratt raw p-values."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from benchmark.optimization.utils.significance import signed_rank_exact

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
TABLES = BASE / "tables"
LOCKED = REPO / "benchmark/optimization/results/main/campaigns.csv.gz"

DATASETS = ["B-H", "Suzuki", "CHA", "Ir-Br", "TrpB", "dye_lasers"]
df_locked = pd.read_csv(LOCKED)


def load_dir(folder: Path, n: int = 100, budget: int = 100):
    vals, hits = [], []
    for s in range(1, n + 1):
        p = folder / f"{s:03d}.json"
        d = json.loads(p.read_text())
        c = min(int(d["cost"]), budget) if d["hit"] else budget
        vals.append(float(c))
        hits.append(bool(d["hit"]))
    return np.array(vals), np.array(hits)


def has_task(base_dir: Path, ds: str, model: str) -> bool:
    if ds == "B-H":
        return all((base_dir / f"BH{i}" / model).is_dir() for i in range(1, 6))
    return (base_dir / ds / model).is_dir()


def load_task(base_dir: Path, ds: str, model: str = "synbo", budget: int = 100):
    if ds == "B-H":
        tasks = [load_dir(base_dir / f"BH{i}" / model, n=50, budget=budget) for i in range(1, 6)]
        vals = np.stack([t[0] for t in tasks], axis=0)
        hits = np.stack([t[1] for t in tasks], axis=0)
        return vals.sum(axis=0), float(vals.mean()), float(np.median(vals)), int(hits.sum()), 250
    v, h = load_dir(base_dir / ds / model, n=100, budget=budget)
    return v, float(v.mean()), float(np.median(v)), int(h.sum()), 100


def load_locked(ds: str, method: str = "SynBO"):
    sub = df_locked[(df_locked["dataset"] == ds) & (df_locked["method"] == method) & (df_locked["representation"] != "onehot")]
    sub = sub.sort_values(["task", "seed"])
    if ds == "B-H":
        s = sub.groupby("seed")["capped_experiments"].sum().sort_index().values.astype(float)
        return s, float(sub["capped_experiments"].mean()), float(sub["capped_experiments"].median()), int(sub["hit"].sum()), len(sub)
    v = sub["capped_experiments"].values.astype(float)
    return v, float(v.mean()), float(np.median(v)), int(sub["hit"].sum()), len(sub)


def p_raw(a: np.ndarray, b: np.ndarray) -> float:
    return float(signed_rank_exact(np.rint(a - b))["p_raw"])


def main():
    TABLES.mkdir(parents=True, exist_ok=True)

    # ---- TABLE A1: 2x2 Kernel x Representation ----
    rows = []
    print("\n================ TABLE A1: 2x2 KERNEL x REPRESENTATION ================")
    for ds in DATASETS:
        hn = load_locked(ds, "SynBO")
        sn = load_locked(ds, "SynBO-std")
        ho = load_task(RUNS / "descriptors" / "desc_onehot", ds, "synbo")
        so = load_task(RUNS / "descriptors" / "desc_onehot", ds, "std")
        rows.append(dict(
            dataset=ds, n=hn[4],
            synbo_desc=round(hn[1], 2), synbo_desc_hits=hn[3],
            std_desc=round(sn[1], 2), std_desc_hits=sn[3],
            diff_desc=round(hn[1] - sn[1], 2), p_desc=p_raw(hn[0], sn[0]),
            synbo_oh=round(ho[1], 2), synbo_oh_hits=ho[3],
            std_oh=round(so[1], 2), std_oh_hits=so[3],
            diff_oh=round(ho[1] - so[1], 2), p_oh=p_raw(ho[0], so[0]),
            diff_synbo_desc_vs_std_oh=round(hn[1] - so[1], 2), p_synbo_desc_vs_std_oh=p_raw(hn[0], so[0]),
        ))
    df1 = pd.DataFrame(rows)
    df1.to_csv(TABLES / "table_a1_2x2_kernel_rep.csv", index=False)
    print(df1.to_string(index=False))

    # ---- TABLE A2: All 21 Descriptor Arms ----
    native_lbl = {"B-H": "DFT (main)", "Suzuki": "DFT (main)", "CHA": "DFT+proc (main)",
                  "Ir-Br": "Mordred (main)", "TrpB": "Atchley (main)", "dye_lasers": "16d frag (main)"}
    desc_dirs = [("Mordred", "desc_mordred"), ("RDKit", "desc_rdkit"), ("xTB", "desc_xtb"),
                 ("BLOSUM62", "desc_BLOSUM62"), ("VHSE", "desc_VHSE"), ("Z-scale", "desc_Z-scale"), ("One-hot", "desc_onehot")]
    rows = []
    for ds in DATASETS:
        a, b = load_locked(ds, "SynBO"), load_locked(ds, "SynBO-std")
        rows.append(dict(dataset=ds, descriptor=native_lbl[ds], is_main=True, n=a[4],
                         synbo=round(a[1], 2), synbo_hits=a[3], std=round(b[1], 2), std_hits=b[3],
                         diff=round(a[1] - b[1], 2), pct=round(100 * (a[1] - b[1]) / b[1], 1), p=p_raw(a[0], b[0])))
        for lbl, key in desc_dirs:
            bd = RUNS / "descriptors" / key
            if has_task(bd, ds, "synbo") and has_task(bd, ds, "std"):
                a, b = load_task(bd, ds, "synbo"), load_task(bd, ds, "std")
                rows.append(dict(dataset=ds, descriptor=lbl, is_main=False, n=a[4],
                                 synbo=round(a[1], 2), synbo_hits=a[3], std=round(b[1], 2), std_hits=b[3],
                                 diff=round(a[1] - b[1], 2), pct=round(100 * (a[1] - b[1]) / b[1], 1), p=p_raw(a[0], b[0])))
    df2 = pd.DataFrame(rows)
    df2.to_csv(TABLES / "table_a2_descriptors_21arms.csv", index=False)

    # ---- TABLE A3: Scale Sensitivity (30/30 COMPLETE!) ----
    print("\n================ TABLE A3: SCALE SENSITIVITY (30/30 COMPLETE) ================")
    rows = []
    for ds in DATASETS:
        for sc in ["0.5", "0.707", "1.0", "1.5", "2.0"]:
            if sc == "1.0":
                a, b = load_locked(ds, "SynBO"), load_locked(ds, "SynBO-std")
            else:
                bd = RUNS / "scales" / f"scale_{sc}"
                a, b = load_task(bd, ds, "synbo"), load_task(bd, ds, "std")
            rows.append(dict(dataset=ds, scale=sc, n=a[4],
                             synbo=round(a[1], 2), synbo_hits=a[3], std=round(b[1], 2), std_hits=b[3],
                             diff=round(a[1] - b[1], 2), p=p_raw(a[0], b[0])))
    df3 = pd.DataFrame(rows)
    df3.to_csv(TABLES / "table_a3_scale_sensitivity_30arms.csv", index=False)
    print(f"Scale wins for SynBO: {(df3['diff'] < 0).sum()}/{len(df3)}")
    print(df3[df3["dataset"] == "dye_lasers"].to_string(index=False))

    # ---- TABLE A4: Output Transform (1.0x d_rms, ALL 6 DATASETS) ----
    print("\n================ TABLE A4: OUTPUT TRANSFORM (1.0x d_rms, 6 DATASETS) ================")
    rows = []
    for ds in DATASETS:
        yj = load_locked(ds, "SynBO")
        lin = load_task(RUNS / "output_transform" / "linear_zscore", ds, "synbo")
        rows.append(dict(
            dataset=ds, n=yj[4],
            yj_mean=round(yj[1], 2), yj_med=round(yj[2], 1), yj_hits=yj[3],
            lin_mean=round(lin[1], 2), lin_med=round(lin[2], 1), lin_hits=lin[3],
            diff_yj_minus_lin=round(yj[1] - lin[1], 2), p=p_raw(yj[0], lin[0]),
        ))
    df4 = pd.DataFrame(rows)
    df4.to_csv(TABLES / "table_a4_output_transform_1x.csv", index=False)
    print(df4.to_string(index=False))

    # ---- TABLE A5: Interaction Order (Order-1 vs Order-2 vs Order-3) ----
    print("\n================ TABLE A5: INTERACTION ORDER (1 vs 2 vs 3) ================")
    rows = []
    for ds in DATASETS:
        o2 = load_locked(ds, "SynBO")
        o1 = load_task(RUNS / "order" / "order_1", ds, "synbo")
        if ds == "Ir-Br":
            o3 = o2  # d=2 factors -> identical
            d3, p3 = 0.0, 1.0
            o3_m, o3_h = o2[1], o2[3]
        else:
            o3 = load_task(RUNS / "order" / "order_3", ds, "synbo")
            d3, p3 = o3[1] - o2[1], p_raw(o3[0], o2[0])
            o3_m, o3_h = o3[1], o3[3]
        rows.append(dict(
            dataset=ds, n=o2[4],
            order1=round(o1[1], 2), order1_hits=o1[3], diff_o1_minus_o2=round(o1[1] - o2[1], 2), p_o1_vs_o2=p_raw(o1[0], o2[0]),
            order2=round(o2[1], 2), order2_hits=o2[3],
            order3=round(o3_m, 2), order3_hits=o3_h, diff_o3_minus_o2=round(d3, 2), p_o3_vs_o2=p3,
        ))
    df5 = pd.DataFrame(rows)
    df5.to_csv(TABLES / "table_a5_interaction_order.csv", index=False)
    print(df5.to_string(index=False))

    # ---- TABLE A6: Order Weights Mechanism ----
    print("\n================ TABLE A6: ORDER WEIGHTS (Native vs Fixed / Equal / Free) ================")
    rows = []
    for ds in DATASETS:
        nat = load_locked(ds, "SynBO")
        fx = load_task(RUNS / "order_weights" / "fixed_decay", ds, "synbo")
        eq = load_task(RUNS / "order_weights" / "equal_mass", ds, "synbo")
        fr = load_task(RUNS / "order_weights" / "free_mass", ds, "synbo")
        rows.append(dict(
            dataset=ds, n=nat[4],
            native=round(nat[1], 2), native_hits=nat[3],
            fixed_decay=round(fx[1], 2), fixed_hits=fx[3], diff_fixed=round(fx[1] - nat[1], 2), p_fixed=p_raw(fx[0], nat[0]),
            equal_mass=round(eq[1], 2), equal_hits=eq[3], diff_equal=round(eq[1] - nat[1], 2), p_equal=p_raw(eq[0], nat[0]),
            free_mass=round(fr[1], 2), free_hits=fr[3], diff_free=round(fr[1] - nat[1], 2), p_free=p_raw(fr[0], nat[0]),
        ))
    df6 = pd.DataFrame(rows)
    df6.to_csv(TABLES / "table_a6_order_weights.csv", index=False)
    print(df6.to_string(index=False))

    # ---- TABLE A7: Lengthscale Learning Granularity ----
    print("\n================ TABLE A7: LENGTHSCALE GRANULARITY (ARD vs Block-Iso vs Fixed d_rms) ================")
    rows = []
    for ds in DATASETS:
        ard = load_locked(ds, "SynBO")
        iso = load_task(RUNS / "lengthscale_granularity" / "block_iso", ds, "synbo")
        fix = load_task(RUNS / "lengthscale_granularity" / "fixed_drms", ds, "synbo")
        rows.append(dict(
            dataset=ds, n=ard[4],
            ard=round(ard[1], 2), ard_hits=ard[3],
            block_iso=round(iso[1], 2), iso_hits=iso[3], diff_iso=round(iso[1] - ard[1], 2), p_iso=p_raw(iso[0], ard[0]),
            fixed_drms=round(fix[1], 2), fix_hits=fix[3], diff_fix=round(fix[1] - ard[1], 2), p_fix=p_raw(fix[0], ard[0]),
        ))
    df7 = pd.DataFrame(rows)
    df7.to_csv(TABLES / "table_a7_lengthscale_granularity.csv", index=False)
    print(df7.to_string(index=False))


if __name__ == "__main__":
    main()
