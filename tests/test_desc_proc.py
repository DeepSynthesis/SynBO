import numpy as np
import pandas as pd

from synbo.descriptor.desc_proc import (
    array_standardization,
    normalize_desc_dict,
    refine_desc_dict,
)


def test_array_standardization_fits_full_known_space():
    values = np.array([[0.0], [10.0], [20.0]])

    transformed = array_standardization(values, desc_normalize="minmax")

    np.testing.assert_allclose(transformed[:, 0], [0.0, 0.5, 1.0])


def test_normalize_desc_dict_fits_each_candidate_reagent_block():
    desc_dict = {
        "solvent": pd.DataFrame(
            {"polarity": [10.0, 20.0, 30.0]},
            index=["candidate_a", "candidate_b", "history_only"],
        ),
        "base": pd.DataFrame(
            {"size": [100.0, 300.0]},
            index=["base_a", "base_b"],
        ),
    }
    condition_dict = {
        "solvent": ["candidate_a", "candidate_b"],
        "base": ["base_a", "base_b"],
    }

    normalized = normalize_desc_dict(
        desc_dict,
        condition_dict,
        ["solvent", "base"],
        desc_normalize="minmax",
    )

    np.testing.assert_allclose(normalized["solvent"].loc[["candidate_a", "candidate_b"], "polarity"], [0.0, 1.0])
    assert normalized["solvent"].loc["history_only", "polarity"] == 2.0
    np.testing.assert_allclose(normalized["base"]["size"], [0.0, 1.0])


def test_auto_select_removes_constant_descriptor_columns():
    desc_dict = {
        "solvent": pd.DataFrame(
            {
                "constant_a": [1.0, 1.0, 1.0],
                "varying": [0.0, 1.0, 2.0],
                "constant_b": [5.0, 5.0, 5.0],
            },
            index=["a", "b", "c"],
        )
    }

    refined = refine_desc_dict(desc_dict, ["solvent"], "auto_select")

    assert refined["solvent"].shape == (3, 1)
    np.testing.assert_allclose(refined["solvent"].iloc[:, 0], [0.0, 1.0, 2.0])
