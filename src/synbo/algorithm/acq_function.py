import numpy as np
import torch
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.optim import optimize_acqf_discrete
from torch import Tensor

from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event


class BaseAcquisitionFunction:
    """Common discrete optimisation adapter for native BoTorch acquisitions."""

    def __init__(self, device: torch.device, reporter: ReporterLike = None):
        self.device = device
        self.reporter = coerce_reporter(reporter)
        self.acquisition_function = None
        self.recommend_type: list[str] = []

    def optimize_acqf_discrete(
        self, q: int, choices: Tensor, max_batch_size: int = 1024, progress: object = None, task: object = None, unique: bool = True
    ) -> tuple[Tensor, Tensor]:
        """Optimise an acquisition over a finite candidate set sequentially."""
        if q <= 0:
            raise ValueError("q must be positive")
        if choices.ndim != 2 or choices.shape[0] == 0:
            raise ValueError("choices must be a non-empty two-dimensional tensor")

        selected, value = optimize_acqf_discrete(
            acq_function=self.acquisition_function,
            q=min(q, choices.shape[0]) if unique else q,
            choices=choices.to(self.device),
            unique=unique,
            max_batch_size=max_batch_size,
        )
        if progress is not None and task is not None:
            progress.update(task, advance=1)
        emit_event(
            self.reporter,
            "progress_update",
            "optimization.acquisition",
            "Native BoTorch acquisition optimization complete",
        )
        self.recommend_type = ["---"] * selected.shape[0]
        return selected, value.reshape(-1).repeat(selected.shape[0])


class EIAcquisitionFunction(BaseAcquisitionFunction):
    """qLogEI for a single objective."""

    def __init__(self, model, sampler, train_y: Tensor, device, reporter=None):
        super().__init__(device, reporter=reporter)
        self.acquisition_function = qLogExpectedImprovement(model=model, best_f=train_y.max(), sampler=sampler)


class EHVIAcquisitionFunction(BaseAcquisitionFunction):
    """qLogEHVI for noiseless multi-objective optimisation."""

    def __init__(self, model, sampler, ref_point, partitioning, device, reporter=None):
        super().__init__(device, reporter=reporter)
        self.acquisition_function = qLogExpectedHypervolumeImprovement(
            model=model, sampler=sampler, ref_point=ref_point, partitioning=partitioning
        )


class UCBAcquisitionFunction(BaseAcquisitionFunction):
    """qUCB, optionally scalarised with objective weights."""

    def __init__(self, model, sampler, device, beta: float = 2.0, weights=None, reporter=None):
        super().__init__(device, reporter=reporter)
        objective = None
        if weights is not None:
            weights = weights.to(device)
            objective = GenericMCObjective(lambda Z, X: Z @ weights)
        self.acquisition_function = qUpperConfidenceBound(model=model, beta=beta, sampler=sampler, objective=objective)


class ParetoFrontCalculator:
    """Calculate the non-dominated front for maximisation objectives."""

    @staticmethod
    def calculate_target_function(points: np.ndarray, progress: object = None, task: object = None) -> Tensor:
        if len(points) == 0:
            return torch.empty((0, 0), dtype=torch.double)
        front = []
        for point in points:
            if progress is not None and task is not None:
                progress.update(task, advance=1)
            if any(np.all(existing >= point) and np.any(existing > point) for existing in front):
                continue
            front = [existing for existing in front if not (np.all(point >= existing) and np.any(point > existing))]
            front.append(point)
        return torch.tensor(np.asarray(front), dtype=torch.double)
