"""Build structure-keyed fragment descriptors for the dye Protocol A comparison."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "optimization"
REFERENCE = BASE / "comparison_results/library_protocol_A_100x100_batch2"
DESIGN = REFERENCE / "inputs/dye_lasers/design.json"
FEATURES = HERE / "features"


def prepare():
    from synbo.descriptor.spoc_desc import SPOCDescriptor
    meta = json.loads(DESIGN.read_text())
    for factor, levels in zip(meta["factors"], meta["levels"]):
        calc = SPOCDescriptor(levels, levels)
        calc.rdkit_descriptor()
        table = pd.DataFrame(calc.desc_array, index=levels, columns=calc.desc_names)
        table = table.loc[:, np.isfinite(table).all() & (table.nunique() > 1)]
        assert not table.duplicated().any()
        table.to_csv(FEATURES / f"rdkit_{factor}.csv", index_label="smiles")


if __name__ == "__main__":
    prepare()
