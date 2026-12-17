from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SamplingMethod = Literal["lhs", "sobol", "kmeans", "hypersphere", "random"]
NormalizationMethod = Literal["minmax", "zscore", "l2", "none"]
OutputFiletype = Literal["csv", "excel", "xlsx", "json"]
SurrogateModel = Literal["HCGP", "GP", "additive_gp", "anova_gp", "RF", "BNN", "BayesianRidge"]
AcquisitionFunction = Literal["EI", "EHVI", "UCB"]


class MetricSettings(BaseModel):
    """Optimization direction, expected range, and relative objective weight."""

    model_config = ConfigDict(extra="forbid")

    opt_direct: Literal["max", "min"] = "max"
    opt_range: tuple[float, float] = (0.0, 100.0)
    metric_weight: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def validate_range(self) -> "MetricSettings":
        if self.opt_range[0] >= self.opt_range[1]:
            raise ValueError("opt_range lower bound must be less than its upper bound")
        return self


class DescriptorFile(BaseModel):
    """A descriptor file and the column used to identify reaction conditions."""

    model_config = ConfigDict(extra="forbid")

    path: Path
    index_col: str = "SMILES"
    fillna: bool = False

    @model_validator(mode="before")
    @classmethod
    def accept_path_shorthand(cls, value: Any) -> Any:
        return {"path": value} if isinstance(value, str) else value


class InitializationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=5, ge=1)
    desc_normalize: NormalizationMethod = "zscore"
    sampling_method: SamplingMethod = "lhs"
    refine_desc: str = "auto_select"


class BayesianOptimizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sg_model: SurrogateModel = "HCGP"
    acq_func: AcquisitionFunction = "EHVI"
    accuracy: Literal["tiny", "low", "medium", "high", "ultra"] = "medium"
    inter_order: int = Field(default=2, ge=1)


class OptimizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=5, ge=1)
    desc_normalize: NormalizationMethod = "zscore"
    refine_desc: str = "auto_select"
    device: str = "auto"
    drop_rxn: bool = False
    bo: BayesianOptimizationSettings = Field(default_factory=BayesianOptimizationSettings)

    @field_validator("device")
    @classmethod
    def validate_device(cls, value: str) -> str:
        if value in {"auto", "cpu", "cuda"}:
            return value
        if value.startswith("cuda:") and value.removeprefix("cuda:").isdigit():
            return value
        raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")


class OutputSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path | None = None
    filetype: OutputFiletype = "csv"
    figure_output: list[str] = Field(default_factory=list)
    figure_path: Path | None = None
    suffix: str | None = None
    transpose: bool = False


class CLIConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    opt_metrics: list[str] = Field(min_length=1)
    opt_metric_settings: list[MetricSettings] | None = None
    condition_dict: dict[str, list[str | int | float]] = Field(min_length=1)
    descriptor_files: dict[str, DescriptorFile] | None = None
    random_seed: int = 42
    progress_level: Literal[0, 1, 2] = 2
    initialization: InitializationSettings = Field(default_factory=InitializationSettings)
    optimization: OptimizationSettings = Field(default_factory=OptimizationSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_fields(cls, value: Any) -> Any:
        """Accept the previous flat format while serialising only the new schema."""
        if not isinstance(value, Mapping):
            return value
        config = dict(value)
        if "opt_metric_settings" not in config and "opt_direct_info" in config:
            config["opt_metric_settings"] = config.pop("opt_direct_info")

        initialization = dict(config.get("initialization", {}))
        optimization = dict(config.get("optimization", {}))
        output = dict(config.get("output", {}))
        for field in ("desc_normalize", "refine_desc"):
            if field in config:
                legacy_value = config.pop(field)
                initialization.setdefault(field, legacy_value)
                optimization.setdefault(field, legacy_value)
        if optimization.get("optimize_method") == "BO":
            optimization.pop("optimize_method")
        if "optimization_kwargs" in config:
            optimization.setdefault("bo", config.pop("optimization_kwargs"))
        if "output_filetype" in config:
            output.setdefault("filetype", config.pop("output_filetype"))
        config["initialization"] = initialization
        config["optimization"] = optimization
        config["output"] = output
        return config

    @model_validator(mode="after")
    def validate_descriptor_keys_and_metrics(self) -> "CLIConfig":
        if len(set(self.opt_metrics)) != len(self.opt_metrics) or any(not metric.strip() for metric in self.opt_metrics):
            raise ValueError("opt_metrics must contain unique, non-empty names")
        if self.opt_metric_settings is not None and len(self.opt_metric_settings) != len(self.opt_metrics):
            raise ValueError("opt_metric_settings must provide one item for each opt_metrics entry")
        if self.descriptor_files is not None and set(self.descriptor_files) != set(self.condition_dict):
            raise ValueError("descriptor_files keys must exactly match condition_dict keys")
        if len(self.opt_metrics) > 1 and self.optimization.bo.acq_func == "EI":
            raise ValueError("EI supports one objective; use EHVI or UCB for multiple objectives")
        return self
