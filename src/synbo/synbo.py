from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from rich.rule import Rule

from synbo.utils.export_data import save_df

from .algorithm.geometry import LibraryGeometry, candidate_order
from .algorithm.outcome import OutcomeStandardizer
from .optimize import Optimizer
from .descriptor.desc_proc import (
    array_process,
    normalize_desc_dict,
    reaction_list_to_descriptor_array,
    refine_desc_dict,
)
from .utils.util_func import check_desc_completeness, generate_onehot_desc, track_called, get_opt_type
from .initialize import Initializer
from .utils.logger import _logger_default, console
from .utils.reporter import EventType, ReporterLike, coerce_reporter, emit_event

DEFAULT_METRIC_SETTINGS = {"opt_direct": "max", "opt_range": [0, 100], "metric_weight": 1.0}


class ReactionOptimizer:
    """Optimize a discrete reaction space."""

    def __init__(
        self,
        opt_metrics: str | Sequence[str],
        opt_metric_settings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        opt_type: Literal["init", "opt", "auto"] = "auto",
        random_seed: int = 42,
        progress_level: int | None = None,
        save_dir: str | Path | None = None,
        reporter: ReporterLike = None,
    ) -> None:
        if isinstance(opt_metrics, str):
            opt_metrics = [opt_metrics]
        else:
            opt_metrics = list(opt_metrics)
        if not opt_metrics or not all(isinstance(metric, str) and metric for metric in opt_metrics):
            raise ValueError("opt_metrics must contain at least one non-empty metric name")

        if opt_metric_settings is None:
            opt_metric_settings = [{} for _ in opt_metrics]
        elif isinstance(opt_metric_settings, Mapping):
            opt_metric_settings = [opt_metric_settings] * len(opt_metrics)
        else:
            opt_metric_settings = list(opt_metric_settings)
        if len(opt_metric_settings) != len(opt_metrics):
            raise ValueError("opt_metric_settings must provide one mapping for each optimization metric")
        if not all(isinstance(setting, Mapping) for setting in opt_metric_settings):
            raise TypeError("opt_metric_settings must be a mapping or a sequence of mappings")
        opt_metric_settings = [{**DEFAULT_METRIC_SETTINGS, **setting} for setting in opt_metric_settings]
        for setting in opt_metric_settings:
            if setting["opt_direct"] not in {"max", "min"}:
                raise ValueError("opt_direct must be 'max' or 'min'")
            if len(setting["opt_range"]) != 2 or setting["opt_range"][0] > setting["opt_range"][1]:
                raise ValueError("opt_range must be [lower, upper]")
            if setting["metric_weight"] <= 0:
                raise ValueError("metric_weight must be positive")

        if opt_type not in ["init", "opt", "auto"]:
            raise ValueError("opt_type must be 'init', 'opt' or 'auto'")

        if progress_level is None:
            progress_level = 2
        if progress_level not in (0, 1, 2):
            raise ValueError("progress_level must be 0, 1, or 2")

        _logger_default._set_muted(progress_level != 2)

        self.condition_dict = {}
        self.feasible_rxn_space: pd.DataFrame | None = None
        self.desc_dict = {}
        self.opt_metrics = opt_metrics
        self.opt_metric_settings = opt_metric_settings
        self.opt_type = opt_type
        self.batch_id = 0
        self.random_seed = random_seed
        self.progress_level = progress_level
        self.reporter = coerce_reporter(reporter)

        self._set_random_seeds(random_seed)

        self.save_dir = Path(save_dir) if save_dir else Path.cwd()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.opt_console = console

        self.opt_console.print(
            Panel(
                f"[bold blue]ReactionOptimizer initialized[/bold blue]\n" f"Metrics: {', '.join(self.opt_metrics)}\n" f"Mode: {opt_type}",
                title="Reaction Optimizer",
                expand=False,
            )
        )
        self._emit(
            "summary",
            "optimizer",
            "ReactionOptimizer initialized",
            payload={"metrics": self.opt_metrics, "mode": opt_type, "save_dir": str(self.save_dir)},
        )

    def _emit(
        self,
        event_type: EventType,
        stage: str,
        message: str = "",
        **kwargs: Any,
    ) -> None:
        emit_event(self.reporter, event_type, stage, message, **kwargs)

    def _set_random_seeds(self, seed: int) -> None:
        """Set global random seeds for reproducibility.

        Args:
            seed: Random seed to use
        """
        import random

        random.seed(seed)

        np.random.seed(seed)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def load_rxn_space(self, condition_dict: Mapping[str, Sequence[Any] | pd.Series | pd.DataFrame]) -> None:
        """Load reaction condition space.

        Args:
            condition_dict: Dictionary of condition types and their possible values
        """
        if not condition_dict:
            raise ValueError("condition_dict cannot be empty")
        normalized_conditions: dict[str, list[str]] = {}
        for condition_type, values in condition_dict.items():
            if isinstance(values, pd.DataFrame):
                if condition_type not in values.columns:
                    raise ValueError(f"Condition type '{condition_type}' is not a DataFrame column")
                raw_values = values[condition_type].tolist()
            elif isinstance(values, (Sequence, pd.Series)) and not isinstance(values, (str, bytes)):
                raw_values = list(values)
            else:
                raise TypeError(f"Conditions for '{condition_type}' must be a sequence, Series, or DataFrame")
            names = ["None" if pd.isna(value) else str(value) for value in raw_values]
            if not names:
                raise ValueError(f"Condition type '{condition_type}' cannot be empty")
            if len(names) != len(set(names)):
                duplicates = sorted({value for value in names if names.count(value) > 1})
                raise ValueError(f"Condition type '{condition_type}' contains duplicate values: {duplicates}")
            # Preserve numeric ordering for temperature/concentration grids while
            # retaining deterministic ordering for heterogeneous labels.
            try:
                normalized_conditions[condition_type] = ["None" if pd.isna(value) else str(value) for value in sorted(raw_values)]
            except TypeError:
                normalized_conditions[condition_type] = sorted(names)

        self.condition_types = list(normalized_conditions)
        self.condition_dict = normalized_conditions
        self.feasible_rxn_space = None

        table = Table(title="Reaction Space Summary")
        table.add_column("Condition Type", style="cyan")
        table.add_column("Count", style="magenta", justify="right")
        table.add_column("Sample Values", style="yellow")

        for ctype, values in self.condition_dict.items():
            sample_str = ", ".join(map(str, values[:3]))
            if len(values) > 6:
                sample_str += "..."
            table.add_row(ctype, str(len(values)), sample_str)

        self.opt_console.print(table)
        self._emit(
            "summary",
            "reaction_space",
            "Reaction space loaded",
            level="success",
            payload={
                "condition_types": self.condition_types,
                "condition_counts": {key: len(values) for key, values in self.condition_dict.items()},
                "reaction_space_size": self.get_rxn_space_size(),
            },
        )

    @track_called
    def load_feasible_rxn_space(self, feasible_df: pd.DataFrame) -> None:
        """Load an explicit list of feasible reaction-condition combinations.

        ``feasible_df`` should contain one row per selectable combination and
        one column for each condition type. When ``load_rxn_space`` has already
        been called, those condition types define the required columns and
        allowable levels. Otherwise, the condition types and levels are inferred
        directly from ``feasible_df``.
        """
        if not isinstance(feasible_df, pd.DataFrame):
            raise TypeError("feasible_df must be a pandas DataFrame")
        if feasible_df.empty:
            raise ValueError("feasible_df cannot be empty")

        if self.condition_dict:
            condition_types = list(self.condition_types)
            missing_columns = [condition_type for condition_type in condition_types if condition_type not in feasible_df.columns]
            if missing_columns:
                raise ValueError(f"feasible_df is missing condition columns: {missing_columns}")
        else:
            condition_types = list(feasible_df.columns)
            if not condition_types:
                raise ValueError("feasible_df must contain at least one condition column")
            inferred_conditions = {
                condition_type: feasible_df[condition_type].drop_duplicates().tolist() for condition_type in condition_types
            }
            self.load_rxn_space(inferred_conditions)

        feasible_conditions = feasible_df.loc[:, condition_types].copy()
        for condition_type in condition_types:
            feasible_conditions[condition_type] = feasible_conditions[condition_type].map(
                lambda value: "None" if pd.isna(value) else str(value)
            )

        feasible_conditions = feasible_conditions.drop_duplicates(ignore_index=True)

        for condition_type in condition_types:
            allowed_values = set(map(str, self.condition_dict[condition_type]))
            unknown_values = sorted(set(feasible_conditions[condition_type]) - allowed_values)
            if unknown_values:
                raise ValueError(f"feasible_df contains values for '{condition_type}' that are not in the reaction space: {unknown_values}")

        self.feasible_rxn_space = feasible_conditions

        self.opt_console.print(
            f"✓ Loaded [bold]{len(feasible_conditions):,}[/bold] feasible reaction combinations",
            style="green",
        )
        self._emit(
            "message",
            "reaction_space.feasible",
            f"Loaded {len(feasible_conditions):,} feasible reaction combinations",
            level="success",
            payload={"num_combinations": len(feasible_conditions)},
        )

    def load_desc(self, desc_dict: Mapping[str, pd.DataFrame] | None = None) -> None:
        """Load descriptor dictionary.

        Args:
            desc_dict: Optional descriptor dictionary. If None, uses OneHot encoding.

        Raises:
            AssertionError: If condition types don't match
        """
        if desc_dict is None:
            self.opt_console.print("No descriptor dictionary provided; using one-hot encoding.", style="yellow")
            self._emit(
                "message",
                "descriptors",
                "No descriptor dictionary provided, using OneHot encoding as alternative",
                level="warning",
            )
            self.desc_dict = generate_onehot_desc(self.condition_dict)
        else:
            if set(desc_dict.keys()) != set(self.condition_types):
                raise ValueError("Condition types do not match")
            self.desc_dict = {name: dataframe.copy() for name, dataframe in desc_dict.items()}

        for condition_type, descriptor_table in self.desc_dict.items():
            if not isinstance(descriptor_table, pd.DataFrame):
                raise TypeError(f"Descriptors for '{condition_type}' must be a pandas DataFrame")
            descriptor_table.index = descriptor_table.index.astype(str)
            if descriptor_table.index.has_duplicates:
                raise ValueError(f"Descriptor index for '{condition_type}' contains duplicates")
            not_numeric_col = [column for column in descriptor_table.columns if not pd.api.types.is_numeric_dtype(descriptor_table[column])]

            if not_numeric_col:
                self.opt_console.print(
                    f"🚨 Warning: Non-numeric columns found in descriptors for {condition_type} condition type,"
                    f"including {not_numeric_col}."
                    "Now removing these columns...",
                    style="bold yellow",
                )
                self._emit(
                    "message",
                    "descriptors",
                    f"Non-numeric columns found in descriptors for {condition_type}; removing these columns",
                    level="warning",
                    payload={"condition_type": condition_type, "columns": not_numeric_col},
                )
            self.desc_dict[condition_type] = descriptor_table.drop(columns=not_numeric_col)
            if self.desc_dict[condition_type].shape[1] == 0:
                raise ValueError(f"Descriptors for '{condition_type}' have no numeric columns")

        self.opt_console.print("✓ Descriptors loaded successfully", style="green")
        self._emit(
            "message",
            "descriptors",
            "Descriptors loaded successfully",
            level="success",
            payload={"descriptor_shapes": {key: value.shape for key, value in self.desc_dict.items()}},
        )

    @track_called
    def load_prev_rxn(self, prev_rxn_info: pd.DataFrame, drop_rxn: bool = False) -> None:
        """Load previous reaction information.

        Args:
            prev_rxn_info: DataFrame containing previous reaction data
            drop_rxn: Whether to drop reactions with missing species

        Raises:
            ValueError: If species not found in condition space
        """

        if not isinstance(prev_rxn_info, pd.DataFrame):
            raise TypeError("prev_rxn_info must be a pandas DataFrame")
        prev_rxn_info = prev_rxn_info.copy()
        if "batch" not in prev_rxn_info:
            raise ValueError("Previous reaction data must include a 'batch' column")
        self.opt_type = "opt" if self.opt_type == "auto" else self.opt_type

        missing_types = [t for t in self.condition_types if t not in prev_rxn_info.columns]
        if missing_types:
            raise ValueError(f"Missing condition types: {missing_types}")

        prev_rxn_info[self.condition_types] = prev_rxn_info[self.condition_types].astype(str)
        if not self.desc_dict:
            raise ValueError("Descriptor dictionary is empty. Load descriptors before loading previous reactions.")

        for condition_type in self.condition_types:
            missing_species = set(prev_rxn_info[condition_type]) - set(self.desc_dict[condition_type].index.astype(str))

            if missing_species:
                if drop_rxn:
                    self.opt_console.print(
                        f"Warning: {missing_species} not in {condition_type} descriptor table, dropping these reactions", style="yellow"
                    )
                    self._emit(
                        "message",
                        "previous_reactions",
                        f"Missing species in {condition_type} descriptor table; dropping these reactions",
                        level="warning",
                        payload={"condition_type": condition_type, "missing_species": sorted(missing_species)},
                    )
                    prev_rxn_info = prev_rxn_info[~prev_rxn_info[condition_type].isin(missing_species)]
                else:
                    raise ValueError(f"{missing_species} not in {condition_type} descriptor table")

        # Coerce all objectives together so partially missing rows never leak into training.
        for opt_metric in self.opt_metrics:
            if opt_metric not in prev_rxn_info:
                raise ValueError(f"Previous reaction data is missing objective '{opt_metric}'")
            prev_rxn_info[opt_metric] = pd.to_numeric(prev_rxn_info[opt_metric], errors="coerce")
        invalid_metrics = prev_rxn_info[self.opt_metrics].isna().any(axis=1)
        if invalid_metrics.any():
            if drop_rxn:
                prev_rxn_info = prev_rxn_info.loc[~invalid_metrics].copy()
            else:
                raise ValueError("Some target properties are missing or non-numeric. Use drop_rxn=True to remove those rows.")

        if prev_rxn_info.empty:
            raise ValueError("Cannot input previous data.")
        self.prev_rxn_info = prev_rxn_info
        self.batch_id = int(prev_rxn_info["batch"].max()) + 1
        self.opt_console.print(f"✓ Loaded {len(prev_rxn_info)} previous reactions", style="green")
        self._emit(
            "message",
            "previous_reactions",
            f"Loaded {len(prev_rxn_info)} previous reactions",
            level="success",
            payload={"num_reactions": len(prev_rxn_info), "next_batch_id": self.batch_id},
        )

    def run(self, batch_size: int = 5, desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore") -> None:
        """Run optimization or initialization.

        Args:
            batch_size: Number of reactions to recommend
            desc_normalize: Descriptor normalization method
        """

        if self.opt_type == "auto":
            if getattr(self, "_load_prev_rxn_called", False):
                self.opt_type = "opt"
            else:
                self.opt_type = "init"

        self.opt_console.print(Rule(title="🚀 Running Calculation", style="bold"))

        self.opt_console.print(
            "Running settings:\n"
            f"_ Optimization type: [bold]{get_opt_type(self.opt_type)}[/bold]\n"
            f"_ Batch size: [bold]{batch_size}[/bold]\n"
            f"_ Normalization: [bold]{desc_normalize}[/bold]\n"
        )
        self._emit(
            "message",
            "run",
            "Running calculation",
            payload={"opt_type": self.opt_type, "batch_size": batch_size, "desc_normalize": desc_normalize},
        )

        if self.opt_type == "init":
            self.initialize(batch_size=batch_size, desc_normalize=desc_normalize)
        elif self.opt_type == "opt":
            self.optimize(batch_size=batch_size, desc_normalize=desc_normalize)
        else:
            raise ValueError("opt_type must be 'init' or 'opt'")

    def initialize(
        self,
        batch_size: int = 5,
        desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
        sampling_method: Literal["sobol", "random", "lhs", "kmeans", "hypersphere"] = "lhs",
        refine_desc: str = "auto_select",
    ) -> None:
        """Initialize reaction optimization with initial sampling.

        Args:
            batch_size: Number of initial samples
            desc_normalize: Descriptor normalization method
            sampling_method: Sampling strategy for initial points
        """
        init_total = 4
        init_current = 0

        def advance_init(description: str) -> None:
            nonlocal init_current
            init_current += 1
            self._emit(
                "progress_update",
                "initialization",
                description,
                current=init_current,
                total=init_total,
            )

        self._emit(
            "progress_start",
            "initialization",
            "Initializing reaction conditions",
            total=init_total,
            payload={"batch_size": batch_size, "sampling_method": sampling_method},
        )

        if self.progress_level == 1:
            with self._single_progress("Initializing reaction conditions", total=4) as progress:
                task = progress.task_ids[0]
                check_desc_completeness(self.desc_dict, self.condition_dict)
                progress.update(task, advance=1, description="Preparing reaction descriptors")
                advance_init("Preparing reaction descriptors")

                _, total_name_arr, total_desc_arr = self._descriptor_space(refine_desc, desc_normalize, 0)
                progress.update(task, advance=1, description="Normalizing descriptors")
                advance_init("Normalizing descriptors")

                progress.update(task, advance=1, description=f"Sampling with {sampling_method}")
                advance_init(f"Sampling with {sampling_method}")

                initializer = Initializer(
                    numerical_data=total_desc_arr,
                    name_data=total_name_arr,
                    random_seed=self.random_seed,
                    progress_level=0,
                    reporter=self.reporter,
                )
                self.selected_conditions = initializer.sampling(method=sampling_method, batch_size=batch_size)
                progress.update(task, advance=1, description="Initialization complete")
                advance_init("Initialization complete")
        else:
            check_desc_completeness(self.desc_dict, self.condition_dict)
            advance_init("Preparing reaction descriptors")

            _, total_name_arr, total_desc_arr = self._descriptor_space(refine_desc, desc_normalize, self.progress_level)
            advance_init("Normalizing descriptors")

            initializer = Initializer(
                numerical_data=total_desc_arr,
                name_data=total_name_arr,
                random_seed=self.random_seed,
                progress_level=self.progress_level,
                reporter=self.reporter,
            )
            advance_init(f"Sampling with {sampling_method}")
            self.selected_conditions = initializer.sampling(method=sampling_method, batch_size=batch_size)
            advance_init("Initialization complete")

        self.recommend_type = ["EXPLORE"] * len(self.selected_conditions)

        self.pred_mean = None
        self.pred_std = None

        self.opt_console.print(
            f"✓ Selected [bold]{batch_size}[/bold] initial conditions using [bold]{sampling_method}[/bold] sampling", style="green"
        )
        self._emit(
            "progress_end",
            "initialization",
            "Initialization complete",
            current=init_total,
            total=init_total,
            level="success",
            payload={"batch_size": batch_size, "sampling_method": sampling_method},
        )

    def _candidate_levels(self):
        if self.feasible_rxn_space is None:
            return self.condition_dict
        return {k: self.feasible_rxn_space[k].unique().tolist() for k in self.condition_types}

    def _descriptor_space(self, refine_desc, desc_normalize, progress_level):
        levels = self._candidate_levels()
        blocks = refine_desc_dict(self.desc_dict, self.condition_types, refine_desc, reporter=self.reporter)
        blocks = normalize_desc_dict(blocks, levels, self.condition_types, desc_normalize)
        if self.feasible_rxn_space is None:
            names, rows = array_process(blocks, levels, self.condition_types, "pass",
                                        progress_level=progress_level, reporter=self.reporter)
        else:
            names, rows = self._feasible_rxn_arrays(blocks)
        return blocks, names, rows

    def _feasible_rxn_arrays(self, desc_dict: dict[str, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
        if self.feasible_rxn_space is None:
            raise RuntimeError("No feasible reaction space was loaded")

        total_name_arr = self.feasible_rxn_space[self.condition_types].to_numpy(dtype=object)
        total_desc_arr = reaction_list_to_descriptor_array(
            self.feasible_rxn_space,
            desc_dict,
            self.condition_types,
        )
        self.opt_console.print(f"Using [bold]{len(total_name_arr):,}[/bold] feasible reaction combinations", style="green")
        return total_name_arr, total_desc_arr

    def optimize(
        self,
        batch_size: int = 5,
        desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
        refine_desc: str = "auto_select",
        optimize_method: str = "BO",
        device: str = "auto",
        **optimization_kwargs: Any,
    ) -> None:
        """Optimize reaction conditions using Bayesian Optimization."""
        if not getattr(self, "_load_prev_rxn_called", False):
            raise RuntimeError("No previous reaction information was loaded. Call load_prev_rxn() before optimize().")

        self._emit(
            "progress_start",
            "optimization",
            "Optimizing reaction conditions",
            total=8,
            payload={"batch_size": batch_size, "method": optimize_method},
        )
        if self.progress_level == 1:
            with self._single_progress("Optimizing reaction conditions", total=8) as progress:
                task = progress.task_ids[0]
                self._optimize_impl(
                    batch_size=batch_size,
                    desc_normalize=desc_normalize,
                    refine_desc=refine_desc,
                    optimize_method=optimize_method,
                    device=device,
                    progress=progress,
                    task=task,
                    **optimization_kwargs,
                )
        else:
            self._optimize_impl(
                batch_size=batch_size,
                desc_normalize=desc_normalize,
                refine_desc=refine_desc,
                optimize_method=optimize_method,
                device=device,
                progress=None,
                task=None,
                **optimization_kwargs,
            )

    def _optimize_impl(
        self,
        batch_size: int,
        desc_normalize: Literal["minmax", "zscore", "l2", "none"],
        refine_desc: str,
        optimize_method: str,
        device: str,
        progress: Progress | None,
        task: int | None,
        **optimization_kwargs: Any,
    ) -> None:
        completed_steps = 0

        def advance(description: str) -> None:
            nonlocal completed_steps
            completed_steps += 1
            if progress is not None and task is not None:
                progress.update(task, advance=1, description=description)
            self._emit(
                "progress_update",
                "optimization",
                description,
                current=completed_steps,
                total=8,
            )

        advance("Checking descriptor completeness")

        check_desc_completeness(self.desc_dict, self.condition_dict)
        advance("Preparing reaction descriptors")

        processed_desc_dict, total_name_arr, total_desc_arr = self._descriptor_space(
            refine_desc, desc_normalize, 0 if self.progress_level == 1 else self.progress_level
        )
        descriptor_dims = [processed_desc_dict[k].shape[1] for k in self.condition_types]
        advance("Preparing previous reactions")

        done_arr_desc = reaction_list_to_descriptor_array(
            self.prev_rxn_info,
            processed_desc_dict,
            self.condition_types,
        )
        done_name = self.prev_rxn_info[self.condition_types].to_numpy()
        advance("Preparing training data")

        done_arr_metrics = {k: self.prev_rxn_info[k].values for k in self.opt_metrics}

        y_scaler = OutcomeStandardizer()
        raw_metrics = np.array(list(done_arr_metrics.values())).T
        normalized_metrics = y_scaler.fit_transform(raw_metrics).T

        if device == "auto":
            device = torch.device(f"cuda") if torch.cuda.is_available() else torch.device("cpu")
        elif device.split(":")[0] == "cuda" and torch.cuda.is_available():
            try:
                device = torch.device(device)
                if device.index is not None and device.index >= torch.cuda.device_count():
                    raise ValueError(f"CUDA device index {device.index} is unavailable")
            except (IndexError, RuntimeError, ValueError):
                self.opt_console.print(f"Device {device} is not valid. Using CPU instead.", style="yellow")
                device = torch.device("cpu")
        else:
            device = torch.device("cpu")

        if device.type == "cpu":
            self.opt_console.print("Now using CPU for optimization.", style="yellow")

        optimizer = Optimizer(
            method=optimize_method,
            random_seed=self.random_seed,
            device=device,
            optimization_kwargs=optimization_kwargs,
            progress_level=self.progress_level,
            save_dir=self.save_dir,
            reporter=self.reporter,
        )
        advance("Filtering candidates")

        done_name_set = {tuple(row) for row in done_name}
        mask = np.array([tuple(row) not in done_name_set for row in total_name_arr], dtype=bool)
        candidate_indices = np.flatnonzero(mask)
        if optimize_method == "BO" and optimization_kwargs.get("sg_model", "HCGP") in {"GP", "HCGP", "anova_gp", "additive_gp"}:
            tables, counts = [], []
            for j, key in enumerate(self.condition_types):
                frequency = pd.Series(total_name_arr[:, j]).value_counts(sort=False)
                tables.append(processed_desc_dict[key].loc[frequency.index].to_numpy())
                counts.append(frequency.to_numpy())
            optimizer.optimizer._geometry = LibraryGeometry.from_counts(tables, counts)
            order = candidate_order(len(mask), self.random_seed)
            candidate_indices = order[mask[order]]

        candidate_X = total_desc_arr[candidate_indices]
        candidate_name = total_name_arr[candidate_indices]
        advance("Running Bayesian optimization")

        self.selected_conditions, self.recommend_type, self.pred_mean, self.pred_std = optimizer.optimize(
            training_X=done_arr_desc,
            training_y=normalized_metrics,
            candidate_X=candidate_X,
            opt_metric_settings=self.opt_metric_settings,
            batch_size=batch_size,
            candidate_name=candidate_name,
            descriptor_dims=descriptor_dims,
        )
        advance("Finalizing recommendations")

        if self.pred_mean is not None and self.pred_std is not None:
            scaled_mean = self.pred_mean
            self.pred_mean = y_scaler.inverse_transform(scaled_mean)
            self.pred_std = y_scaler.inverse_std(scaled_mean, self.pred_std)

        exploit_count = sum(1 for recommendation in self.recommend_type if recommendation.lower() == "exploit")
        explore_count = sum(1 for recommendation in self.recommend_type if recommendation.lower() == "explore")

        self.opt_console.print(
            Panel(
                f"[green]Optimization complete[/green]\n"
                f"Recommended: {batch_size} conditions\n"
                f"Exploit: {exploit_count} | Explore: {explore_count}\n"
                f"Method: {optimize_method} | Device: {device}",
                title="Results Summary",
            )
        )
        advance("Optimization complete")
        self._emit(
            "progress_end",
            "optimization",
            "Optimization complete",
            current=8,
            total=8,
            level="success",
            payload={
                "batch_size": batch_size,
                "method": optimize_method,
                "exploit": exploit_count,
                "explore": explore_count,
                "device": str(device),
            },
        )

    def _single_progress(self, description: str, total: int) -> Progress:
        progress_console = Console(theme=getattr(self.opt_console, "theme", None), force_terminal=True, color_system="auto")
        progress = Progress(
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=progress_console,
        )
        progress.add_task(description=description, total=total)
        return progress

    def save_results(
        self,
        filetype: Literal["csv", "excel", "xlsx", "json"] = "csv",
        figure_output: Sequence[str] | None = None,
        figure_path: str | Path | None = None,
        suffix: str | None = None,
        transpose: bool = False,
        save_dir: str | Path | None = None,
    ) -> Path:
        """Save recommendations to file.

        Args:
            save_dir: Optional directory override for this export
            filetype: Output file format
            figure_output: List of figure types to generate
            figure_path: Path for figures
            suffix: Optional filename suffix
        """
        if not hasattr(self, "selected_conditions"):
            raise RuntimeError("No recommendations are available. Run initialize() or optimize() first.")
        export_dir = Path(save_dir) if save_dir is not None else self.save_dir
        self._emit(
            "progress_start",
            "export",
            "Saving recommendations",
            total=1,
            payload={"filetype": filetype, "save_dir": str(export_dir)},
        )

        pred_info = None
        if self.pred_mean is not None and self.pred_std is not None:
            pred_info = {}
            for i, metric in enumerate(self.opt_metrics):
                pred_info[f"pred {metric}"] = [f"{mean:.2f}±{sigma:.2f}" for mean, sigma in zip(self.pred_mean[:, i], self.pred_std[:, i])]

        output_path = save_df(
            save_path=export_dir,
            filetype=filetype,
            selected_conditions=self.selected_conditions,
            condition_dict=self.condition_dict,
            recommend_type=self.recommend_type,
            batch_id=self.batch_id,
            pred_info=pred_info,
            opt_metrics=self.opt_metrics,
            figure_output=figure_output,
            figure_path=figure_path,
            suffix=suffix,
            transpose=transpose,
            reporter=self.reporter,
        )
        self._emit(
            "progress_end",
            "export",
            "Recommendations saved",
            current=1,
            total=1,
            level="success",
            payload={"path": str(output_path), "filetype": filetype},
        )
        return output_path

    def get_rxn_space_size(self) -> int:
        """Get the size of the reaction space.

        Returns:
            Size of the reaction space
        """
        if self.feasible_rxn_space is not None:
            return len(self.feasible_rxn_space)
        size = 1
        for values in self.condition_dict.values():
            size *= len(values)
        return size

    def get_descriptor_shape(self) -> int:
        """Get the shape of the descriptor array.

        Returns:
            Shape of the descriptor array
        """
        if not self.desc_dict:
            raise ValueError("Descriptor dictionary is empty. Load descriptors first.")
        total_shape = 0
        for desc_df in self.desc_dict.values():
            total_shape += desc_df.shape[1]
        return total_shape

    def calculate_current_hv(self, batch_id: int | None = None, reference_point_multiplier: float = 1.0) -> dict[str, Any]:
        """Calculate hypervolume (HV) for current optimization progress.

        Args:
            batch_id: Optional batch ID to calculate HV up to. If None, uses all available data
            reference_point_multiplier: Multiplier for reference point (default: 1.0)

        Returns:
            Dictionary containing:
                - 'hv': Hypervolume value
                - 'hv_normalized': Normalized hypervolume (0 to 1)
                - 'total_hv': Total theoretical hypervolume (reference)
                - 'num_points': Number of points used in calculation
                - 'batch_id': Batch ID used for calculation

        Raises:
            ValueError: If prev_rxn_info has not been loaded
        """
        from synbo.utils.hv_calculator import calculate_hypervolume_for_batch

        if not hasattr(self, "prev_rxn_info") or self.prev_rxn_info is None:
            raise ValueError("Previous reaction information must be loaded before calculating hypervolume. Call load_prev_rxn() first.")

        if batch_id is None:
            batch_id = getattr(self, "batch_id", None)

        hv_result = calculate_hypervolume_for_batch(
            prev_rxn_info=self.prev_rxn_info,
            opt_metrics=self.opt_metrics,
            opt_metric_settings=self.opt_metric_settings,
            batch_id=batch_id,
            reference_point_multiplier=reference_point_multiplier,
        )

        return hv_result

    def reagent_importance_anal(
        self,
        desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
        refine_desc: str = "auto_select",
        device: str = "auto",
        inter_order: int = 3,
    ) -> pd.DataFrame:
        """Return normalized reagent-type importance for each optimization metric.

        Importance values sum to one per metric.
        """
        from synbo.analysis import analyze_reagent_importance

        if not hasattr(self, "prev_rxn_info") or self.prev_rxn_info is None:
            raise ValueError(
                "Previous reaction information must be loaded before reagent " "importance analysis. Call load_prev_rxn() first."
            )

        return analyze_reagent_importance(
            self.prev_rxn_info,
            desc_dict=self.desc_dict,
            condition_dict=self._candidate_levels(),
            reagent_types=self.condition_types,
            opt_metrics=self.opt_metrics,
            opt_metric_settings=self.opt_metric_settings,
            desc_normalize=desc_normalize,
            refine_desc=refine_desc,
            device=device,
            max_order=inter_order,
            random_seed=self.random_seed,
        )

    def reagent_comb_importance_anal(
        self,
        order: int,
        desc_normalize: Literal["minmax", "zscore", "l2", "none"] = "zscore",
        refine_desc: str = "auto_select",
        device: str = "auto",
        inter_order: int = 2,
    ) -> pd.DataFrame:
        """Return all HCGP subset weights at one interaction order.

        Returned importance values are ``alpha_r * w_{r,S}``, with ``r = order``
        and ``|S| = r``, excluding the signal variance ``sigma_f^2``.
        Values sum to the order weight ``alpha_r`` for each metric.
        """
        from synbo.analysis import analyze_reagent_importance_raw

        if not hasattr(self, "prev_rxn_info") or self.prev_rxn_info is None:
            raise ValueError(
                "Previous reaction information must be loaded before reagent " "combination analysis. Call load_prev_rxn() first."
            )

        return analyze_reagent_importance_raw(
            self.prev_rxn_info,
            order=order,
            desc_dict=self.desc_dict,
            condition_dict=self._candidate_levels(),
            reagent_types=self.condition_types,
            opt_metrics=self.opt_metrics,
            opt_metric_settings=self.opt_metric_settings,
            desc_normalize=desc_normalize,
            refine_desc=refine_desc,
            device=device,
            max_order=inter_order,
            random_seed=self.random_seed,
        )

    def calculate_hv_by_batch(self, reference_point_multiplier: float = 1.0) -> pd.DataFrame:
        """Calculate hypervolume for each batch cumulatively.

        This method calculates the hypervolume at each batch, including all data
        from previous batches. This shows the progress of optimization over time.

        Args:
            reference_point_multiplier: Multiplier for reference point (default: 1.0)

        Returns:
            DataFrame with columns:
                - 'batch': Batch index
                - 'hv': Hypervolume value
                - 'hv_normalized': Normalized hypervolume (0 to 1)
                - 'num_points': Cumulative number of points

        Raises:
            ValueError: If prev_rxn_info has not been loaded
        """
        from synbo.utils.hv_calculator import calculate_hypervolume_by_batch

        if not hasattr(self, "prev_rxn_info") or self.prev_rxn_info is None:
            raise ValueError("Previous reaction information must be loaded before calculating hypervolume. Call load_prev_rxn() first.")

        hv_results = calculate_hypervolume_by_batch(
            prev_rxn_info=self.prev_rxn_info,
            opt_metrics=self.opt_metrics,
            opt_metric_settings=self.opt_metric_settings,
            reference_point_multiplier=reference_point_multiplier,
        )

        return hv_results
