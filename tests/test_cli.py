import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from synbo.cli import app
from synbo.cli_config import CLIConfig

runner = CliRunner()


def test_create_config_emits_a_minimal_validated_schema(tmp_path):
    config_path = tmp_path / "synbo.json"

    result = runner.invoke(app, ["create-config", "--output", str(config_path)])

    assert result.exit_code == 0, result.stdout
    config = CLIConfig.model_validate_json(config_path.read_text())
    assert config.initialization.sampling_method == "lhs"
    assert config.optimization.bo.sg_model == "HCGP"
    assert config.optimization.bo.acq_func == "EI"
    assert config.optimization.bo.accuracy == "medium"
    assert config.optimization.bo.inter_order == 2
    assert config.output.filetype == "csv"


def test_validate_rejects_unknown_bo_parameters(tmp_path):
    config_path = tmp_path / "invalid.json"
    config_path.write_text(
        json.dumps(
            {
                "opt_metrics": ["yield"],
                "condition_dict": {"solvent": ["THF"]},
                "optimization": {"bo": {"not_a_real_parameter": 1}},
            }
        )
    )

    result = runner.invoke(app, ["validate", str(config_path)])

    assert result.exit_code == 1
    assert "not_a_real_parameter" in result.stdout


def test_init_rejects_invalid_method_before_running(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"opt_metrics": ["yield"], "condition_dict": {"solvent": ["THF", "DMF"]}}))

    result = runner.invoke(app, ["init", str(config_path), "--method", "not-a-method"])

    assert result.exit_code != 0
    assert "Invalid command-line override" in result.stderr


def test_multi_objective_config_rejects_ei():
    with pytest.raises(ValidationError, match="EI supports one objective"):
        CLIConfig.model_validate(
            {
                "opt_metrics": ["yield", "selectivity"],
                "condition_dict": {"solvent": ["THF", "DMF"]},
                "optimization": {"bo": {"acq_func": "EI"}},
            }
        )


def test_simple_bo_configuration_and_legacy_aliases_are_supported():
    config = CLIConfig.model_validate(
        {
            "opt_metrics": ["yield"],
            "opt_direct_info": [{"opt_direct": "max", "opt_range": [0, 100]}],
            "condition_dict": {"solvent": ["THF", "DMF"]},
            "desc_normalize": "zscore",
            "refine_desc": "filter_0.8",
            "optimization_kwargs": {
                "sg_model": "RF",
                "acq_func": "EHVI",
                "accuracy": "low",
            },
            "output_filetype": "json",
        }
    )

    assert config.initialization.desc_normalize == "zscore"
    assert config.optimization.refine_desc == "filter_0.8"
    assert config.optimization.bo.sg_model == "RF"
    assert config.optimization.bo.acq_func == "EHVI"
    assert config.optimization.bo.accuracy == "low"
    assert config.output.filetype == "json"
