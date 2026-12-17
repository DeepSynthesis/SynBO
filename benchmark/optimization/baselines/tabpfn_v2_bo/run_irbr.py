"""Run TabPFN on the existing 100-seed Ir-Br benchmark with frozen Mordred inputs."""

import json
import os
from pathlib import Path
import sys

from run_top05 import run_design


def load_irbr_design(reference: Path) -> dict:
    archived = json.loads((reference / "config.json").read_text())
    frozen = json.loads((reference / "tabpfn_frozen_features.json").read_text())
    assert archived["initial_n"] == archived["batch_size"] == 2
    assert archived["budget"] == 100 and archived["target_quantile"] == .999
    assert archived["threshold"] == 2.675062079 and archived["qualifying_candidates"] == 3
    assert archived["seeds"] == list(range(1, 101))
    assert archived["descriptor_dims"] == [453, 312] and frozen["IR"]["varying_columns"] == 765
    return dict(
        seeds=archived["seeds"], budget=archived["budget"], target_quantile=archived["target_quantile"],
        protocols={"A": {"initial": archived["initial_n"], "batch": archived["batch_size"]}},
        tasks={"IR": {"dataset": "Ir-Br", "target": "rate_constant", "factors": ["CN", "NN"],
                     "threshold": archived["threshold"], "candidates": 1152,
                     "synbo_dims": archived["descriptor_dims"]}},
        tabpfn_frozen_features=frozen, sample_by_choice=True,
    )


if __name__ == "__main__":
    reference, output = (Path(arg).resolve() for arg in sys.argv[1:3])
    run_design(reference, output, load_irbr_design(reference),
               os.environ.get("TABPFN_BENCH_GPUS", "0,1,2,3").split(","),
               int(os.environ.get("TABPFN_BENCH_WORKERS_PER_GPU", "2")))
