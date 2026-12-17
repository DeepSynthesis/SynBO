"""Validate the Protocol A trajectories and compare paired capped counts."""
from itertools import combinations
import json
import sys

import numpy as np
import pandas as pd

from prepare import BASE, HERE, REFERENCE
from run import ARMS, RUNS

sys.path.insert(0, str(BASE))
from utils.significance import holm, signed_rank_exact


def summarize():
    source = BASE.parent / "datasets/dye_lasers/dye_lasers.csv"
    data = pd.read_csv(source)
    eligible = ((data.peak_score > .67) & (data.spectral_overlap < .20) & (data.fluo_rate > .16)).to_numpy()
    assert len(data) == 3458 and eligible.sum() == 54
    np.testing.assert_array_equal(data["index"], np.arange(len(data)))
    rows = []
    arms = ("archived", *ARMS)
    for seed in range(1, 101):
        start = np.random.default_rng(seed).permutation(len(data))[:2].tolist()
        for arm in arms:
            if arm == "archived":
                folder = REFERENCE / "runs/dye_lasers/synbo" / f"seed_{seed:03d}"
                ids = json.loads((folder / "trajectory.json").read_text())
            else:
                trace = json.loads((RUNS / arm / f"{seed:03d}.json").read_text())
                assert (trace["arm"], trace["seed"]) == (arm, seed)
                ids = trace["ids"]
            assert ids[:2] == start and 2 <= len(ids) <= 100 and len(ids) % 2 == 0
            assert len(set(ids)) == len(ids) and all(type(i) is int and 0 <= i < len(data) for i in ids)
            hit_positions = np.flatnonzero(eligible[ids])
            first = int(hit_positions[0])+1 if len(hit_positions) else None
            cost = min(2*((first+1)//2), 100) if first is not None else 100
            assert cost == len(ids)
            if arm == "archived":
                stored = json.loads((folder / "result.json").read_text())
                assert stored["experiments"] == cost and stored["success"] == (first is not None)
            rows.append(dict(arm=arm, seed=seed, cost=cost, hit=first is not None, first_hit=first))
    campaigns = pd.DataFrame(rows)
    campaigns["first_hit"] = campaigns.first_hit.astype("Int64")
    campaigns.to_csv(HERE / "campaigns.csv", index=False)
    summary = campaigns.groupby("arm", sort=False).agg(
        starts=("seed", "count"), mean_cost=("cost", "mean"), median_cost=("cost", "median"), hits=("hit", "sum"))
    summary.to_csv(HERE / "summary.csv")
    rng = np.random.default_rng(20261125)
    boot = rng.integers(100, size=(50000, 100))
    paired = []
    costs = campaigns.pivot(index="seed", columns="arm", values="cost")
    for reference, arm in combinations(arms, 2):
        diff = (costs[arm] - costs[reference]).to_numpy()
        low, high = np.quantile(diff[boot].mean(axis=1), [.025, .975])
        paired.append(dict(arm=arm, reference=reference, mean_difference=diff.mean(), ci_low=low,
                           ci_high=high, faster=(diff<0).sum(), tied=(diff==0).sum(), slower=(diff>0).sum(),
                           signed_rank_p=signed_rank_exact(diff)["p_raw"]))
    paired = pd.DataFrame(paired)
    paired["p_holm_6"] = holm(paired.signed_rank_p)
    paired.to_csv(HERE / "paired.csv", index=False)
    print(summary.to_string())
    print(paired.to_string(index=False))


if __name__ == "__main__":
    summarize()
