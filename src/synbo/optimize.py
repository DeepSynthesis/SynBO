from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch

from synbo.utils.logger import console
from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event
from synbo.algorithm.bo_core import BayesianOptimizer


class Optimizer:
    """Dispatch optimization to the selected engine."""

    def __init__(
        self,
        method: str,
        random_seed: int = 42,
        device: torch.device = torch.device("cpu"),
        optimization_kwargs: dict[str, Any] | None = None,
        progress_level: int = 2,
        save_dir: str | Path | None = None,
        reporter: ReporterLike = None,
    ) -> None:
        self.method = method
        self.random_seed = random_seed
        self.opt_console = console
        self.reporter = coerce_reporter(reporter)
        optimization_kwargs = optimization_kwargs or {}

        if self.method == "BO":
            self.optimizer = BayesianOptimizer(
                random_seed=random_seed,
                device=device,
                progress_level=progress_level,
                save_dir=save_dir,
                reporter=self.reporter,
                **optimization_kwargs,
            )
        elif self.method == "random_select":
            self.optimizer = None

        else:
            raise ValueError(f"Unknown optimization method: {self.method}")

    def optimize(
        self,
        training_X: np.ndarray,
        training_y: np.ndarray,
        candidate_X: np.ndarray,
        opt_metric_settings: Sequence[dict[str, Any]],
        batch_size: int = 5,
        candidate_name: np.ndarray = None,
        descriptor_dims: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, list[str], np.ndarray | None, np.ndarray | None]:
        """Fit the selected engine and map its descriptor rows back to conditions."""
        if len(candidate_X) == 0:
            raise ValueError("No untested reaction conditions remain to optimize")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if batch_size > len(candidate_X):
            raise ValueError(f"batch_size ({batch_size}) exceeds {len(candidate_X)} available candidates")
        if self.method == "random_select":
            selected_indices = np.random.default_rng(self.random_seed).choice(len(candidate_X), size=batch_size, replace=False)
            selected_conditions = candidate_name[selected_indices]
            self.opt_console.print("Finished random baseline selection", style="green")
            emit_event(
                self.reporter,
                "summary",
                "optimization.random_select",
                "Finished random baseline selection",
                level="success",
                payload={"batch_size": batch_size},
            )
            return selected_conditions, ["explore"] * batch_size, None, None

        for i, d in enumerate(opt_metric_settings):
            if d["opt_direct"] == "min":
                training_y[i] = -training_y[i]

        training_y = training_y.T

        if self.method in ["BO"]:
            best_samples, recommend_type, pred_mean, pred_std = self.optimizer.optimize(
                training_X=training_X,
                training_y=training_y,
                candidate_X=candidate_X,
                opt_metric_settings=opt_metric_settings,
                batch_size=batch_size,
                descriptor_dims=descriptor_dims,
            )

            selected_indices = []
            available = np.ones(len(candidate_X), dtype=bool)
            for sample in best_samples:
                index = np.flatnonzero(available & np.all(candidate_X == sample, axis=1))[0]
                available[index] = False
                selected_indices.append(index)
            selected_conditions = candidate_name[np.array(selected_indices, dtype=int)]

            self.opt_console.print("Finished optimization", style="green")
            emit_event(
                self.reporter,
                "summary",
                "optimization",
                "Finish optimization",
                level="success",
                payload={"method": self.method, "batch_size": batch_size},
            )
            return selected_conditions, recommend_type, pred_mean, pred_std
        else:
            raise ValueError(f"Unknown optimization method: {self.method}")
