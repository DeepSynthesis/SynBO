import pandas as pd

from synbo import ReactionOptimizer


def test_feasible_rxn_space_limits_optimization_candidates(tmp_path):
    condition_dict = {"base": ["A", "B"], "ligand": ["L1", "L2"]}
    feasible_df = pd.DataFrame({"base": ["A", "B"], "ligand": ["L1", "L2"]})
    prev_rxn_info = pd.DataFrame(
        {
            "batch": [0],
            "base": ["A"],
            "ligand": ["L1"],
            "yield": [10.0],
        }
    )

    optimizer = ReactionOptimizer(
        opt_metrics="yield",
        opt_type="auto",
        progress_level=0,
        save_dir=tmp_path,
    )
    optimizer.load_rxn_space(condition_dict)
    optimizer.load_feasible_rxn_space(feasible_df)
    optimizer.load_desc()
    optimizer.load_prev_rxn(prev_rxn_info)

    optimizer.optimize(batch_size=1, optimize_method="random_select")

    assert optimizer.get_rxn_space_size() == 2
    assert optimizer.selected_conditions.tolist() == [["B", "L2"]]


def test_feasible_rxn_space_can_define_condition_space(tmp_path):
    feasible_df = pd.DataFrame(
        {
            "base": ["A", "B", "B", "B"],
            "ligand": ["L1", "L2", "L2", "L3"],
        }
    )

    optimizer = ReactionOptimizer(
        opt_metrics="yield",
        opt_type="init",
        random_seed=11,
        progress_level=0,
        save_dir=tmp_path,
    )
    optimizer.load_feasible_rxn_space(feasible_df)
    optimizer.load_desc()

    optimizer.initialize(batch_size=3, sampling_method="random", refine_desc="pass")

    feasible_tuples = {("A", "L1"), ("B", "L2"), ("B", "L3")}
    selected_tuples = {tuple(row) for row in optimizer.selected_conditions.tolist()}
    assert optimizer.condition_types == ["base", "ligand"]
    assert optimizer.get_rxn_space_size() == 3
    assert selected_tuples <= feasible_tuples
