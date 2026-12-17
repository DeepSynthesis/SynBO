import pandas as pd

from synbo.utils.hv_calculator import (
    calculate_hypervolume_by_batch,
    calculate_hypervolume_for_batch,
)


def test_calculate_hypervolume_by_batch_empty_input_has_stable_schema():
    prev_rxn_info = pd.DataFrame(columns=["batch", "yield", "selectivity"])
    settings = [
        {"opt_direct": "max", "opt_range": [0.0, 1.0]},
        {"opt_direct": "max", "opt_range": [0.0, 1.0]},
    ]

    result = calculate_hypervolume_by_batch(
        prev_rxn_info=prev_rxn_info,
        opt_metrics=["yield", "selectivity"],
        opt_metric_settings=settings,
    )

    assert result.empty
    assert result.columns.tolist() == [
        "batch",
        "hv",
        "hv_normalized",
        "num_points",
    ]


def test_single_objective_hypervolume_uses_the_best_minimization_point():
    result = calculate_hypervolume_for_batch(
        prev_rxn_info=pd.DataFrame({"batch": [0, 1], "yield": [0.2, 0.8]}),
        opt_metrics=["yield"],
        opt_metric_settings=[{"opt_direct": "max", "opt_range": [0.0, 1.0]}],
    )

    assert result["hv"] == 0.8
    assert result["hv_normalized"] == 0.8
