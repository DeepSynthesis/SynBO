import unittest
from pathlib import Path

import pandas as pd

from synbo import ReactionOptimizer
from synbo.utils.load_data import load_desc_dict


class TestReactionOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests_dir = Path(__file__).parent
        cls.start_file = cls.tests_dir / "testfile" / "start_file.csv"
        cls.desc_dir = cls.tests_dir / "dataset" / "descriptors"
        cls.save_dir = cls.tests_dir / "test_results"
        cls.standard_file = cls.save_dir / "standard.csv"
        cls.save_dir.mkdir(parents=True, exist_ok=True)

        cls.reagent_types = ["base", "ligand", "solvent", "concentration", "temperature"]
        cls.opt_direct_info = [
            {"opt_direct": "max", "opt_range": [0, 100]},
            {"opt_direct": "min", "opt_range": [0, 0.5]},
        ]
        cls.output_suffix = "real_optimization"

        cls.desc_dict, cls.condition_dict = load_desc_dict(
            reagent_types=cls.reagent_types,
            desc_dir=cls.desc_dir,
            name_suffix=["_dft", "_dft", "_dft", "_desc", "_desc"],
            index_col=cls.reagent_types,
            return_condition_dict=True,
        )

    def setUp(self):
        for output_file in self.save_dir.glob(f"*_{self.output_suffix}.csv"):
            output_file.unlink()

    def test_real_optimization_with_descriptor_files_writes_results(self):
        previous_reactions = pd.read_csv(self.start_file, index_col=False)

        optimizer = ReactionOptimizer(
            opt_metrics=["yield", "cost"],
            opt_metric_settings=self.opt_direct_info,
            opt_type="auto",
            progress_level=0,
            random_seed=42,
            save_dir=self.save_dir,
        )
        optimizer.load_rxn_space(condition_dict=self.condition_dict)
        optimizer.load_desc(desc_dict=self.desc_dict)
        optimizer.load_prev_rxn(previous_reactions)

        optimizer.optimize(
            batch_size=5,
            desc_normalize="zscore",
            refine_desc="auto_select",
            optimize_method="BO",
            sg_model="HCGP",
            acq_func="EHVI",
            accuracy="tiny",
            device="cpu",
        )
        output_path = optimizer.save_results(filetype="csv", suffix=self.output_suffix)

        self.assertTrue(output_path.is_file())
        result_df = pd.read_csv(output_path)
        self.assertEqual(len(result_df), 5)
        for col in [*self.reagent_types, "yield", "cost"]:
            self.assertIn(col, result_df.columns)
        self.assertEqual(len(result_df[self.reagent_types].drop_duplicates()), 5)


if __name__ == "__main__":
    unittest.main()
