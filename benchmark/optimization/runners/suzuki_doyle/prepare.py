"""Read the locked Suzuki DFT tables and freeze the paired Suzuki A/B design."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
OUT = EXP / "comparison_results/suzuki_doyle_full4608_100x100"
DATA = EXP.parent / "datasets/suzuki_HTE"
Q = {"A": 2, "B": 5}


def main():
    inputs = OUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA / "suzuki_HTE.csv", float_precision="round_trip")
    frame = raw.copy()
    missing = frame.missing_data.eq("yes")
    frame.loc[missing, "mp_yield"] = 0.0
    assert len(frame) == 4608 and missing.sum() == 13 and frame.mp_yield.notna().all()
    ref = EXP / "comparison_results/cross_dataset_HTE/top05_bh_suzuki_cha_100rounds_tabpfn_v2_bo_aligned_20261119_01/reference"
    spec = json.loads((ref / "config.json").read_text())["tasks"]["Suzuki"]
    factors = spec["factors"]
    assert frame["index"].is_unique and not frame.duplicated(factors).any()
    assert np.prod([frame[f].nunique() for f in factors]) == len(frame)
    cutoff = float(frame.mp_yield.quantile(0.995))
    assert cutoff == spec["threshold"] and (frame.mp_yield >= cutoff).sum() == spec["target_candidates"]
    paper = pd.read_csv(ref / "inputs/Suzuki/candidates.csv", float_precision="round_trip")
    np.testing.assert_array_equal(frame["index"], paper["candidate_id"])
    np.testing.assert_array_equal(frame.mp_yield, paper.mp_yield)
    files = {}
    dimensions = []
    locked = json.loads((HERE.parent / "locked_descriptors.json").read_text())["Suzuki"]
    for factor in factors:
        path = DATA / "descriptors" / f"{factor}_dft.csv"
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != locked[str(path.relative_to(EXP))]:
            raise ValueError(f"Unexpected Suzuki DFT input: {path}")
        table = pd.read_csv(path, index_col="name", float_precision="round_trip")
        assert table.index.is_unique and set(table.index) == set(frame[factor])
        dimensions.append(table.shape[1])
        files[path.name] = checksum
    frame.to_csv(inputs / "candidates.csv", index=False)
    archive = ref / "inputs/Suzuki/initial_ids.json"
    old_starts = json.loads(archive.read_text())
    for seed in range(1, 101):
        perm = np.random.default_rng(seed).permutation(frame["index"].to_numpy()).tolist()
        for protocol, q in Q.items():
            assert perm[:q] == old_starts[str(seed)][protocol]
    meta = dict(
        target="mp_yield",
        threshold=cutoff,
        budget=100,
        protocols=Q,
        factors=factors,
        dimensions=dimensions,
        candidates=len(frame),
        qualifying=int((frame.mp_yield >= cutoff).sum()),
        missing_excluded=0,
        missing_yield_value=0,
        missing_ids=frame.loc[missing, "index"].tolist(),
        source_descriptor_hashes=files,
        starts=old_starts,
        adjusted_starts=[],
        descriptor="dft",
        candidate_hash=hashlib.sha256((inputs / "candidates.csv").read_bytes()).hexdigest(),
    )
    (inputs / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        meta["candidates"],
        meta["dimensions"],
        meta["threshold"],
        meta["qualifying"],
        meta["missing_ids"],
    )


if __name__ == "__main__":
    main()
