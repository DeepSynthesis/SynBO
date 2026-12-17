from contextlib import nullcontext
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
from rich.progress import Progress, TextColumn, BarColumn, MofNCompleteColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn

from botorch.models import ModelListGP
from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
from botorch.sampling.normal import SobolQMCNormalSampler

from synbo.utils.logger import console
from synbo.utils.reporter import ReporterLike, coerce_reporter, emit_event
from synbo.algorithm.sg_model import (
    AdditiveGPSurrogateModel,
    ANOVAGPSurrogateModel,
    BayesianRidgeSurrogateModel,
    BNNSurrogateModel,
    GPSurrogateModel,
    HCGPSurrogateModel,
    RFSurrogateModel,
    SklearnModelWrapper,
)
from synbo.algorithm.acq_function import (
    EHVIAcquisitionFunction,
    UCBAcquisitionFunction,
    EIAcquisitionFunction,
    ParetoFrontCalculator,
)

from synbo.algorithm.geometry import LibraryGeometry

HCGP_WARM_START_VERSION = 7


class BayesianOptimizer:
    def __init__(
        self,
        random_seed: int = 42,
        sg_model: str = "HCGP",
        acq_func: str = "EHVI",
        device: torch.device = torch.device("cpu"),
        accuracy: str = "medium",
        progress_level: int = 2,
        inter_order: int = 2,
        save_dir: str | Path | None = None,
        reporter: ReporterLike = None,
    ):
        self.random_seed = random_seed
        self.console = console
        self.reporter = coerce_reporter(reporter)
        # Accuracy controls the Monte Carlo sample count and acquisition evaluation batch size.
        accuracy_settings = {
            "tiny": (32, 512),
            "low": (64, 1024),
            "medium": (128, 2048),
            "high": (256, 4096),
            "ultra": (512, 8192),
        }
        if accuracy not in accuracy_settings:
            supported_accuracy = ", ".join(accuracy_settings)
            raise ValueError(f"Unknown accuracy: {accuracy}. Supported values: {supported_accuracy}")

        self.mc_num_samples, self.max_batch_size = accuracy_settings[accuracy]
        self.progress_level = progress_level
        self.device = device
        self.inter_order = inter_order
        self._geometry = None
        state_dir = Path.cwd() if save_dir is None else Path(save_dir)
        self.hcgp_warm_start_path = state_dir / "hcgp_warm_start.pt"

        sg_model_classes = {
            "GP": GPSurrogateModel,
            "HCGP": HCGPSurrogateModel,
            "additive_gp": AdditiveGPSurrogateModel,
            "anova_gp": ANOVAGPSurrogateModel,
            "RF": RFSurrogateModel,
            "BNN": BNNSurrogateModel,
            "BayesianRidge": BayesianRidgeSurrogateModel,
        }
        try:
            self.sg_model_class = sg_model_classes[sg_model]
        except KeyError as exc:
            supported_models = ", ".join(sg_model_classes)
            raise ValueError(f"Unknown surrogate model: {sg_model}. Supported values: {supported_models}") from exc

        if acq_func == "EI":
            self.acquisition_function_class = EIAcquisitionFunction
        elif acq_func == "UCB":
            self.acquisition_function_class = UCBAcquisitionFunction
        elif acq_func == "EHVI":
            self.acquisition_function_class = EHVIAcquisitionFunction
        else:
            raise ValueError(f"Unknown acquisition function: {acq_func}")

        self.target_evaluator = ParetoFrontCalculator()

    def _load_warmup(self):
        path = self.hcgp_warm_start_path
        if not path.exists():
            return []
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("version") != HCGP_WARM_START_VERSION:
            return []
        states = payload.get("model_states", [])
        return states if isinstance(states, list) else []

    def _save_warmup(self, states):
        path = self.hcgp_warm_start_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {"version": HCGP_WARM_START_VERSION, "model_states": states},
            temporary_path,
        )
        temporary_path.replace(path)

    def optimize(
        self,
        training_X: np.ndarray,
        training_y: np.ndarray,
        candidate_X: np.ndarray,
        opt_metric_settings: List[dict],
        batch_size: int,
        descriptor_dims: List[int] = None,
    ) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:

        training_X_t = torch.tensor(training_X).double().to(device=self.device)
        training_y_t = torch.tensor(training_y).double()
        training_y_t = self._weight_y(training_y_t, opt_metric_settings).to(device=self.device)
        candidate_X_t = torch.tensor(candidate_X).double()

        progress_context = (
            Progress(
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(bar_width=None),
                TaskProgressColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=self.console,
            )
            if self.progress_level == 2
            else nullcontext(None)
        )

        with progress_context as progress:
            num_models = training_y_t.shape[1]
            task_train = progress.add_task(description="Training surrogate models", total=num_models, start=True) if progress else None
            emit_event(
                self.reporter,
                "progress_start",
                "optimization.training",
                "Training surrogate models",
                total=num_models,
                payload={"num_models": num_models},
            )

            geometry = self._geometry
            if geometry is None and issubclass(self.sg_model_class, GPSurrogateModel):
                rows = np.concatenate((training_X, candidate_X))
                geometry = LibraryGeometry.from_rows(rows, descriptor_dims if descriptor_dims is not None else (rows.shape[1],))
            models = []
            hcgp_warm_states = self._load_warmup() if self.sg_model_class is HCGPSurrogateModel else []
            fitted_hcgp_states = []
            for i in range(num_models):
                if progress:
                    progress.log(f"Fitting model for {i+1}th model...", style="yellow")

                if self.sg_model_class is HCGPSurrogateModel:
                    if descriptor_dims is None:
                        raise ValueError(
                            "HCGP requires descriptor_dims so each kernel component "
                            "can be evaluated on its own condition descriptor block"
                        )
                    model_i = self.sg_model_class(
                        device=self.device,
                        num_dims=training_X_t.shape[1],
                        descriptor_dims=descriptor_dims,
                        max_order=self.inter_order,
                    )
                    if i < len(hcgp_warm_states):
                        model_i.set_init_hparam(hcgp_warm_states[i])

                elif self.sg_model_class in [AdditiveGPSurrogateModel, ANOVAGPSurrogateModel]:
                    if descriptor_dims is None:
                        raise ValueError(
                            "additive_gp and anova_gp require descriptor_dims so each "
                            "kernel component uses its own condition descriptor block"
                        )
                    model_i = self.sg_model_class(
                        device=self.device,
                        num_dims=training_X_t.shape[1],
                        descriptor_dims=descriptor_dims,
                        max_order=self.inter_order,
                    )
                elif self.sg_model_class in [RFSurrogateModel, BNNSurrogateModel]:
                    model_i = self.sg_model_class(device=self.device, num_dims=training_X_t.shape[1], random_seed=self.random_seed)
                elif self.sg_model_class is GPSurrogateModel:
                    model_i = self.sg_model_class(device=self.device, num_dims=training_X_t.shape[1])
                elif self.sg_model_class is BayesianRidgeSurrogateModel:
                    model_i = self.sg_model_class(num_dims=training_X_t.shape[1])

                if isinstance(model_i, GPSurrogateModel):
                    model_i._geometry = geometry
                    model_i.fit(training_X_t, training_y_t[:, i].unsqueeze(-1))
                    models.append(model_i.model)
                    if isinstance(model_i, HCGPSurrogateModel):
                        fitted_hcgp_states.append(model_i.hparam_state_dict())
                else:
                    wrapper = SklearnModelWrapper(model_i)
                    wrapper.fit_surrogate(training_X_t, training_y_t[:, i].unsqueeze(-1))
                    models.append(wrapper)

                if progress:
                    progress.update(task_train, advance=1)
                emit_event(
                    self.reporter,
                    "progress_update",
                    "optimization.training",
                    f"Fitted model {i + 1}/{num_models}",
                    current=i + 1,
                    total=num_models,
                    payload={"model_index": i + 1, "num_models": num_models},
                )

            if fitted_hcgp_states:
                self._save_warmup(fitted_hcgp_states)

            emit_event(
                self.reporter,
                "progress_end",
                "optimization.training",
                "Surrogate model training complete",
                current=num_models,
                total=num_models,
            )

            self.global_model = ModelListGP(*models)

            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([self.mc_num_samples]), seed=self.random_seed)

            num_objectives = len(opt_metric_settings)
            self.pareto_y = None
            self.ref_point = None
            acq_func = None

            if self.acquisition_function_class == EIAcquisitionFunction:
                acq_func = self.acquisition_function_class(
                    model=models[0], sampler=sampler, train_y=training_y_t, device=self.device, reporter=self.reporter
                )
            elif self.acquisition_function_class == EHVIAcquisitionFunction:
                if num_objectives == 1:
                    acq_func = EIAcquisitionFunction(
                        model=models[0],
                        sampler=sampler,
                        train_y=training_y_t,
                        device=self.device,
                        reporter=self.reporter,
                    )
                else:
                    task_pareto = progress.add_task(description="Calculating Pareto frontiers", total=len(training_y) - 1) if progress else None
                    emit_event(
                        self.reporter,
                        "progress_start",
                        "optimization.pareto",
                        "Calculating Pareto frontiers",
                        total=max(len(training_y) - 1, 0),
                    )
                    training_y_np = training_y_t.cpu().numpy()
                    self.pareto_y = self.target_evaluator.calculate_target_function(training_y_np, progress, task_pareto).to(device=self.device)
                    emit_event(
                        self.reporter,
                        "progress_end",
                        "optimization.pareto",
                        "Pareto frontier calculation complete",
                        current=max(len(training_y) - 1, 0),
                        total=max(len(training_y) - 1, 0),
                    )

                    y_min = training_y_t.min(dim=0).values
                    y_max = training_y_t.max(dim=0).values
                    y_range = y_max - y_min

                    ref_point_values = []
                    for i in range(num_objectives):
                        if y_range[i] > 0:
                            ref_val = y_min[i]
                        else:
                            ref_val = y_min[i] - 0.1
                        ref_point_values.append(ref_val)

                    self.ref_point = torch.tensor(ref_point_values, dtype=torch.double, device=self.device)

                    partitioning = NondominatedPartitioning(ref_point=self.ref_point, Y=self.pareto_y)
                    acq_func = self.acquisition_function_class(
                        model=self.global_model,
                        sampler=sampler,
                        ref_point=self.ref_point,
                        partitioning=partitioning,
                        device=self.device,
                        reporter=self.reporter,
                    )
            elif self.acquisition_function_class == UCBAcquisitionFunction:
                weights = torch.tensor([d["metric_weight"] for d in opt_metric_settings], dtype=torch.double, device=self.device)
                acq_func = self.acquisition_function_class(
                    model=self.global_model,
                    sampler=sampler,
                    beta=2.0,
                    weights=weights,
                    device=self.device,
                    reporter=self.reporter,
                )
            else:
                raise ValueError(f"Unknown acquisition function class: {self.acquisition_function_class}")

            if acq_func is not None:
                acq_progress_total = 1
                task_acq_opt = (
                    progress.add_task(description="Optimizing acquisition function", total=acq_progress_total) if progress else None
                )
                emit_event(
                    self.reporter,
                    "progress_start",
                    "optimization.acquisition",
                    "Optimizing acquisition function",
                    total=acq_progress_total,
                    payload={"batch_size": batch_size, "num_candidates": len(candidate_X_t)},
                )
                self.acq_result, _ = acq_func.optimize_acqf_discrete(
                    q=batch_size,
                    choices=candidate_X_t,
                    max_batch_size=self.max_batch_size,
                    unique=True,
                    progress=progress,
                    task=task_acq_opt,
                )
                emit_event(
                    self.reporter,
                    "progress_end",
                    "optimization.acquisition",
                    "Acquisition function optimization complete",
                    current=acq_progress_total,
                    total=acq_progress_total,
                    payload={"batch_size": batch_size, "num_candidates": len(candidate_X_t)},
                )

        if self.device.type == "cuda":
            best_samples = [res.cpu().numpy() for res in self.acq_result]
        else:
            best_samples = [res.numpy() for res in self.acq_result]

        recommend_type = getattr(acq_func, "recommend_type", ["Unknown"] * batch_size)
        pred_mean, pred_std = self._get_predictions()

        for i, d in enumerate(opt_metric_settings):
            if d["opt_direct"] == "min":
                pred_mean[:, i] = -pred_mean[:, i]

        pred_mean = self._unweight_y(torch.tensor(pred_mean), opt_metric_settings).numpy()
        pred_std = self._unweight_y(torch.tensor(pred_std), opt_metric_settings).numpy()
        return best_samples, recommend_type, pred_mean, pred_std

    def _get_predictions(self):
        self.acq_result = self.acq_result.to(device=self.device)

        with torch.no_grad():
            posterior = self.global_model.posterior(self.acq_result)
            pred_mean = posterior.mean
            pred_var = posterior.variance

        if pred_mean.dim() == 3:
            pred_mean = pred_mean.squeeze(0)
            pred_var = pred_var.squeeze(0)

        if pred_mean.dim() != 2:
            raise ValueError(f"Unexpected pred_mean shape: {pred_mean.shape}")

        pred_mean = pred_mean.cpu().numpy()
        pred_var = pred_var.cpu().numpy()
        pred_std = np.sqrt(pred_var)
        return pred_mean, pred_std

    def _weight_y(self, training_y: torch.Tensor, opt_metric_settings: List[dict]) -> torch.Tensor:
        weights = torch.tensor([d["metric_weight"] for d in opt_metric_settings])
        training_y = training_y * weights
        return training_y

    def _unweight_y(self, training_y: torch.Tensor, opt_metric_settings: List[dict]) -> torch.Tensor:
        weights = torch.tensor([d["metric_weight"] for d in opt_metric_settings])
        training_y = training_y / weights
        return training_y
