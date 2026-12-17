"""Shared full-space candidate table, descriptor blocks and campaign validation."""

from __future__ import annotations
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
OUT = EXP / "comparison_results/suzuki_doyle_full4608_100x100"
DATA = EXP.parent / "datasets/suzuki_HTE"


class Design:
    def __init__(self, results=OUT):
        self.results = results
        self.meta = json.loads((results / "inputs/design.json").read_text())
        self.frame = pd.read_csv(OUT / "inputs/candidates.csv", float_precision="round_trip")
        self.ids = self.frame["index"].to_numpy(dtype=int)
        self.positions = {int(v): i for i, v in enumerate(self.ids)}
        self.y = self.frame[self.meta["target"]].to_numpy(dtype=float)
        self.factors = self.meta["factors"]
        self.tables = {
            k: pd.read_csv(
                DATA / "descriptors" / (k + "_dft.csv"), index_col=0, float_precision="round_trip"
            )
            for k in self.factors
        }
        self.codes = np.column_stack(
            [t.index.get_indexer(self.frame[k]) for k, t in self.tables.items()]
        )
        assert self.codes.min() >= 0
        self.arrays = [t.to_numpy() for t in self.tables.values()]
        self.x = np.column_stack([a[self.codes[:, j]] for j, a in enumerate(self.arrays)])
        assert [a.shape[1] for a in self.arrays] == self.meta["dimensions"]

    def starts(self, protocol, seed):
        return [self.positions[i] for i in self.meta["starts"][str(seed)][protocol]]

    def save(self, method, protocol, seed, rows, elapsed):
        rows = np.asarray(rows, dtype=int)
        q = self.meta["protocols"][protocol]
        assert rows[:q].tolist() == self.starts(protocol, seed)
        assert len(rows) == len(set(rows)) and len(rows) <= self.meta["budget"] and len(rows) % q == 0
        hits = np.flatnonzero(self.y[rows] >= self.meta["threshold"])
        count = (int(hits[0]) // q + 1) * q if len(hits) else self.meta["budget"]
        assert count == len(rows)
        path = destination(method, protocol, seed, self.results)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".%d.tmp" % os.getpid())
        tmp.write_text(
            json.dumps(
                dict(
                    method=method,
                    protocol=protocol,
                    seed=seed,
                    candidate_ids=self.ids[rows].tolist(),
                    success=bool(len(hits)),
                    count=count,
                    elapsed_seconds=round(elapsed, 3),
                )
            )
            + "\n"
        )
        tmp.replace(path)


def destination(method, protocol, seed, results=OUT):
    return results / "runs" / method / protocol / ("%03d.json" % seed)


def jobs(method):
    return [(p, s) for s in range(1, 101) for p in ("A", "B") if not destination(method, p, s).exists()]
