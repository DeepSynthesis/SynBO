import pandas as pd

from synbo import ReactionOptimizer


def test_prev_rxn_can_use_values_in_desc_dict_but_not_condition_dict(tmp_path):
    condition_dict = {
        "base": ["base_candidate_1", "base_candidate_2"],
        "ligand": ["ligand_candidate_1", "ligand_candidate_2"],
    }
    desc_dict = {
        "base": pd.DataFrame(
            {
                "base_desc_1": [0.1, 0.2, 0.9],
                "base_desc_2": [1.1, 1.2, 1.9],
            },
            index=["base_candidate_1", "base_candidate_2", "base_history_only"],
        ),
        "ligand": pd.DataFrame(
            {
                "ligand_desc_1": [0.3, 0.4, 0.8],
                "ligand_desc_2": [1.3, 1.4, 1.8],
            },
            index=["ligand_candidate_1", "ligand_candidate_2", "ligand_history_only"],
        ),
    }
    prev_rxn_info = pd.DataFrame(
        {
            "batch": [0, 0, 1],
            "base": ["base_history_only", "base_candidate_1", "base_history_only"],
            "ligand": ["ligand_candidate_1", "ligand_history_only", "ligand_history_only"],
            "yield": [55.0, 63.0, 71.0],
        }
    )

    optimizer = ReactionOptimizer(
        opt_metrics="yield",
        opt_type="auto",
        progress_level=0,
        save_dir=tmp_path,
    )
    optimizer.load_rxn_space(condition_dict=condition_dict)
    optimizer.load_desc(desc_dict=desc_dict)

    optimizer.load_prev_rxn(prev_rxn_info)

    assert "base_history_only" not in optimizer.condition_dict["base"]
    assert "ligand_history_only" not in optimizer.condition_dict["ligand"]
    assert optimizer.prev_rxn_info[["base", "ligand"]].to_dict("records") == [
        {"base": "base_history_only", "ligand": "ligand_candidate_1"},
        {"base": "base_candidate_1", "ligand": "ligand_history_only"},
        {"base": "base_history_only", "ligand": "ligand_history_only"},
    ]


def test_prev_rxn_still_rejects_values_missing_from_desc_dict(tmp_path):
    condition_dict = {
        "base": ["base_candidate_1"],
        "ligand": ["ligand_candidate_1"],
    }
    desc_dict = {
        "base": pd.DataFrame({"base_desc_1": [0.1]}, index=["base_candidate_1"]),
        "ligand": pd.DataFrame({"ligand_desc_1": [0.3]}, index=["ligand_candidate_1"]),
    }
    prev_rxn_info = pd.DataFrame(
        {
            "batch": [0],
            "base": ["base_missing_from_desc"],
            "ligand": ["ligand_candidate_1"],
            "yield": [55.0],
        }
    )

    optimizer = ReactionOptimizer(
        opt_metrics="yield",
        opt_type="auto",
        progress_level=0,
        save_dir=tmp_path,
    )
    optimizer.load_rxn_space(condition_dict=condition_dict)
    optimizer.load_desc(desc_dict=desc_dict)

    try:
        optimizer.load_prev_rxn(prev_rxn_info)
    except ValueError as exc:
        assert "base_missing_from_desc" in str(exc)
        assert "descriptor table" in str(exc)
    else:
        raise AssertionError("load_prev_rxn should reject values missing from desc_dict")
