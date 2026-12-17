from typing import Tuple, Sequence
import numpy as np
import torch
import gpytorch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP

from gpytorch.constraints import GreaterThan
from gpytorch.priors import GammaPrior
from gpytorch.kernels import Kernel, MaternKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood

import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Predictive, Trace_ELBO
from pyro.infer.autoguide import AutoDiagonalNormal
from pyro.nn import PyroModule, PyroSample
from pyro.optim import ClippedAdam
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge

from synbo.algorithm.fixed_anova import FixedANOVAKernel
from synbo.algorithm.hc_kernel import HCKernel
from synbo.algorithm.geometry import LibraryGeometry


class BaseSurrogateModel:
    """Base class for surrogate models"""

    def __init__(self, num_dims: int):
        self.num_dims = num_dims

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        raise NotImplementedError

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class GPSurrogateModel(BaseSurrogateModel):
    """Gaussian Process surrogate model implementation"""

    # Parameters initialized from prior instead of restored from a warm start.
    _PRIOR_INITIALIZED_PARAMETERS: frozenset[str] = frozenset()

    def __init__(self, num_dims: int, device: str):
        super().__init__(num_dims)
        self.device = device
        self.model = None
        self._geometry = None
        self._initial_hyperparameter_state: dict[str, torch.Tensor] | None = None

        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(GammaPrior(2.0, 100.0)).to(self.device)
        self.likelihood.noise = 0.01

    def set_init_hparam(self, state: dict[str, torch.Tensor] | None) -> None:
        self._initial_hyperparameter_state = state

    def hparam_state_dict(self) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("The GP must be fitted before exporting state")
        return {name: parameter.detach().cpu().clone() for name, parameter in self.model.named_parameters()}

    def _restore_initial_hyperparameters(self) -> None:
        if self.model is None or not self._initial_hyperparameter_state:
            return
        current_parameters = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, saved_value in self._initial_hyperparameter_state.items():
                if name in self._PRIOR_INITIALIZED_PARAMETERS:
                    continue
                parameter = current_parameters.get(name)
                if parameter is None or parameter.shape != saved_value.shape:
                    continue
                parameter.copy_(saved_value.to(device=parameter.device, dtype=parameter.dtype))

    def _build_covar_module(self) -> Kernel:
        """Build the standard descriptor-space covariance module."""
        initial_lengthscale = self._geometry.flat if self._geometry is not None else 1.0
        covar_module = ScaleKernel(
            MaternKernel(
                ard_num_dims=self.num_dims,
                lengthscale_prior=GammaPrior(3.0, 3.0 / initial_lengthscale),
            ),
            outputscale_prior=GammaPrior(5.0, 0.5),
        )
        covar_module.base_kernel.lengthscale = initial_lengthscale
        covar_module.outputscale = 1.0
        return covar_module

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Build and train a single GP model"""
        train_x = train_x.to(self.device)
        train_y = train_y.to(self.device)

        domain = self._geometry
        if domain is None:
            # A standalone fit has only the supplied design. BO supplies its
            # complete candidate domain before calling fit, also on warm starts.
            dims = getattr(self, "descriptor_dims", (self.num_dims,))
            self._geometry = LibraryGeometry.from_rows(train_x.detach().cpu().numpy(), dims)
        try:
            covar_module = self._build_covar_module()
        finally:
            self._geometry = domain

        self.model = SingleTaskGP(
            train_X=train_x,
            train_Y=train_y,
            covar_module=covar_module,
            likelihood=self.likelihood,
            mean_module=ConstantMean(),
        ).to(self.device)

        self.model.likelihood.noise_covar.register_constraint(
            "raw_noise",
            GreaterThan(1e-6),
        )
        self._restore_initial_hyperparameters()

        self.model.train()
        self.likelihood.train()

        mll = ExactMarginalLogLikelihood(self.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self.model.eval()
        self.likelihood.eval()


class HCGPSurrogateModel(GPSurrogateModel):
    """Hierarchical combination GP with an order-two block kernel and uniform subsets."""

    # Match the evaluated Slim protocol: restart order masses from their prior
    # each fit while warming block/GP parameters.
    _PRIOR_INITIALIZED_PARAMETERS = frozenset(
        {
            "covar_module.base_kernel.raw_order_decay",
        }
    )

    def __init__(
        self,
        num_dims: int,
        device: str,
        descriptor_dims: Sequence[int],
        max_order: int = 2,
    ):
        super().__init__(
            num_dims=num_dims,
            device=device,
        )
        self.descriptor_dims = tuple(int(dim) for dim in descriptor_dims)
        self.max_order = max_order
        if sum(self.descriptor_dims) != self.num_dims:
            raise ValueError(
                f"descriptor_dims must sum to num_dims ({self.num_dims}); "
                f"received {self.descriptor_dims} with sum {sum(self.descriptor_dims)}"
            )

    def _build_covar_module(self) -> ScaleKernel:
        covar_module = ScaleKernel(
            HCKernel(descriptor_dims=self.descriptor_dims, max_order=self.max_order,
                     _block_scales=self._geometry.blocks if self._geometry is not None else None),
            outputscale_prior=GammaPrior(5.0, 0.5),
        )
        covar_module.outputscale = 1.0
        return covar_module


class ANOVAGPSurrogateModel(GPSurrogateModel):
    """Uncentered, equal-weight ANOVA GP over condition descriptor blocks.

    ``max_order`` includes all orders from one to the requested maximum,
    capped at the number of blocks. Component initialization and the single
    learned signal scale follow the fixed-weight benchmark implementation.
    """

    def __init__(
        self,
        num_dims: int,
        device: str,
        descriptor_dims: Sequence[int],
        max_order: int = 2,
    ):
        super().__init__(num_dims=num_dims, device=device)
        self.descriptor_dims = tuple(int(dim) for dim in descriptor_dims)
        if not self.descriptor_dims or any(dim <= 0 for dim in self.descriptor_dims):
            raise ValueError("descriptor_dims must contain positive descriptor block dimensions")
        if sum(self.descriptor_dims) != self.num_dims:
            raise ValueError(
                f"descriptor_dims must sum to num_dims ({self.num_dims}); "
                f"received {self.descriptor_dims} with sum {sum(self.descriptor_dims)}"
            )
        self.max_order = max_order
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_prior=GammaPrior(2.0, 100.0),
            noise_constraint=GreaterThan(1e-6),
        ).to(self.device)
        self.likelihood.initialize(noise=0.01)

    def _build_covar_module(self) -> FixedANOVAKernel:
        components = []
        start = 0
        scales = self._geometry.blocks if self._geometry is not None else (1.0,) * len(self.descriptor_dims)
        for dim, initial_lengthscale in zip(self.descriptor_dims, scales, strict=True):
            component = MaternKernel(
                nu=2.5,
                active_dims=tuple(range(start, start + dim)),
                ard_num_dims=dim,
                lengthscale_prior=GammaPrior(3.0, 3.0 / initial_lengthscale),
            )
            component.lengthscale = initial_lengthscale
            components.append(component)
            start += dim
        return FixedANOVAKernel(components, max_order=self.max_order)


class AdditiveGPSurrogateModel(ANOVAGPSurrogateModel):
    """Equal-weight additive GP, with optional higher-order interactions."""

    def __init__(
        self,
        num_dims: int,
        device: str,
        descriptor_dims: Sequence[int],
        max_order: int = 1,
    ):
        super().__init__(
            num_dims=num_dims,
            device=device,
            descriptor_dims=descriptor_dims,
            max_order=max_order,
        )


class RFSurrogateModel(BaseSurrogateModel):
    """Random Forest surrogate model."""

    def __init__(self, num_dims: int, device: str = "cpu", n_estimators: int = 200, random_seed: int = 42):
        super().__init__(num_dims)
        self.device = device
        self.n_estimators = n_estimators
        self.random_seed = random_seed
        self.model = RandomForestRegressor(n_estimators=self.n_estimators, min_samples_leaf=10, random_state=random_seed)

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fit the Random Forest model using sklearn"""
        X_np = train_x.cpu().detach().numpy()
        y_np = train_y.cpu().detach().numpy().ravel()

        self.model.fit(X_np, y_np)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return predictive mean and variance."""
        X_np = x.cpu().detach().numpy()

        tree_predictions = np.stack([tree.predict(X_np) for tree in self.model.estimators_])

        mean = np.mean(tree_predictions, axis=0)
        variance = np.var(tree_predictions, axis=0)

        variance = np.maximum(variance, 1e-6)

        mean_tensor = torch.from_numpy(mean).float()
        if mean_tensor.dim() == 1:
            mean_tensor = mean_tensor.unsqueeze(-1)

        var_tensor = torch.from_numpy(variance).float()
        if var_tensor.dim() == 1:
            var_tensor = var_tensor.unsqueeze(-1)

        return mean_tensor, var_tensor


class _BayesianMLP(PyroModule):
    def __init__(self, num_dims: int, hidden_dim: int, prior_scale: float, device: torch.device | str):
        super().__init__()
        self.activation = nn.Tanh()

        self.fc1 = PyroModule[nn.Linear](num_dims, hidden_dim)
        self.fc1.weight = PyroSample(self._normal_prior((hidden_dim, num_dims), prior_scale, device).to_event(2))
        self.fc1.bias = PyroSample(self._normal_prior((hidden_dim,), prior_scale, device).to_event(1))

        self.fc2 = PyroModule[nn.Linear](hidden_dim, hidden_dim)
        self.fc2.weight = PyroSample(self._normal_prior((hidden_dim, hidden_dim), prior_scale, device).to_event(2))
        self.fc2.bias = PyroSample(self._normal_prior((hidden_dim,), prior_scale, device).to_event(1))

        self.out = PyroModule[nn.Linear](hidden_dim, 1)
        self.out.weight = PyroSample(self._normal_prior((1, hidden_dim), prior_scale, device).to_event(2))
        self.out.bias = PyroSample(self._normal_prior((1,), prior_scale, device).to_event(1))

        self.noise = PyroSample(
            dist.LogNormal(
                torch.tensor(-2.0, dtype=torch.double, device=device),
                torch.tensor(0.5, dtype=torch.double, device=device),
            )
        )

    @staticmethod
    def _normal_prior(shape: tuple[int, ...], scale: float, device: torch.device | str):
        return dist.Normal(
            torch.zeros(shape, dtype=torch.double, device=device),
            torch.full(shape, scale, dtype=torch.double, device=device),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        mean = self.out(x).squeeze(-1)
        noise = self.noise
        with pyro.plate("data", x.shape[0]):
            pyro.sample("obs", dist.Normal(mean, noise), obs=None if y is None else y.squeeze(-1))
        return mean.unsqueeze(-1)


class BNNSurrogateModel(BaseSurrogateModel):
    """Bayesian Neural Network surrogate model."""

    def __init__(
        self,
        num_dims: int,
        device: str,
        hidden_dim: int = 32,
        prior_scale: float = 1.0,
        lr: float = 0.01,
        num_steps: int = 200,
        num_samples: int = 32,
        random_seed: int = 42,
        max_input_dims: int | None = 256,
        early_stopping_patience: int | None = 25,
        min_delta: float = 1e-4,
    ):
        super().__init__(num_dims)
        self.device = device
        self.hidden_dim = hidden_dim
        self.prior_scale = prior_scale
        self.lr = lr
        self.num_steps = num_steps
        self.num_samples = num_samples
        self.random_seed = random_seed
        self.max_input_dims = max_input_dims
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.model = None
        self.guide = None
        self.predictive = None
        self._feature_mean = None
        self._feature_components = None
        self._model_num_dims = num_dims
        self._param_store_state = None

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        """Fit the Bayesian Neural Network to training data."""
        pyro.clear_param_store()
        pyro.set_rng_seed(self.random_seed)
        torch.manual_seed(self.random_seed)

        train_x = train_x.to(self.device).double()
        train_y = train_y.to(self.device).double()
        train_x = self._fit_transform_features(train_x)

        self.model = _BayesianMLP(
            num_dims=self._model_num_dims, hidden_dim=self.hidden_dim, prior_scale=self.prior_scale, device=self.device
        ).to(self.device)
        self.guide = AutoDiagonalNormal(self.model)
        svi = SVI(model=self.model, guide=self.guide, optim=ClippedAdam({"lr": self.lr, "clip_norm": 10.0}), loss=Trace_ELBO())

        best_loss = float("inf")
        patience_counter = 0
        for _ in range(self.num_steps):
            loss = float(svi.step(train_x, train_y))

            if self.early_stopping_patience is None:
                continue
            if loss < best_loss - self.min_delta:
                best_loss = loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    break

        self._param_store_state = self._clone_param_store_state(pyro.get_param_store().get_state())
        self.predictive = Predictive(self.model, guide=self.guide, num_samples=self.num_samples, return_sites=("_RETURN", "noise"))

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return predictive mean and variance."""
        if self.model is None or self.guide is None or self.predictive is None or self._param_store_state is None:
            raise RuntimeError("Model must be fitted before calling predict")

        return_device = x.device
        x = x.to(self.device).double()
        x = self._transform_features(x)
        pyro.clear_param_store()
        pyro.get_param_store().set_state(self._clone_param_store_state(self._param_store_state))
        with torch.no_grad():
            samples = self.predictive(x)

        mean_samples = samples["_RETURN"].squeeze(-1)
        mean = mean_samples.mean(dim=0).unsqueeze(-1)
        epistemic_var = mean_samples.var(dim=0, unbiased=False).unsqueeze(-1)
        noise_var = samples["noise"].pow(2).mean().expand_as(epistemic_var)
        variance = torch.clamp(epistemic_var + noise_var, min=1e-6)
        return mean.to(return_device), variance.to(return_device)

    def _fit_transform_features(self, train_x):

        self._feature_mean = None
        self._feature_components = None
        self._model_num_dims = train_x.shape[1]

        if self.max_input_dims is None or train_x.shape[1] <= self.max_input_dims or train_x.shape[0] <= 1:
            return train_x

        n_components = min(self.max_input_dims, train_x.shape[0] - 1, train_x.shape[1])
        if n_components <= 0:
            return train_x

        self._feature_mean = train_x.mean(dim=0, keepdim=True)
        centered = train_x - self._feature_mean
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        self._feature_components = vh[:n_components].T.contiguous()
        self._model_num_dims = n_components
        return centered.matmul(self._feature_components)

    def _transform_features(self, x):
        if self._feature_components is None or self._feature_mean is None:
            return x
        return (x - self._feature_mean).matmul(self._feature_components)

    @staticmethod
    def _clone_param_store_state(state):
        return {
            "params": {name: param.detach().clone() for name, param in state["params"].items()},
            "constraints": state["constraints"].copy(),
        }


class BayesianRidgeSurrogateModel(BaseSurrogateModel):
    """Bayesian Ridge Regression surrogate model."""

    def __init__(self, num_dims: int):
        super().__init__(num_dims)
        self.model = BayesianRidge(max_iter=10, tol=1e-3, fit_intercept=True, compute_score=True)

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        X_np = train_x.cpu().detach().numpy()
        y_np = train_y.cpu().detach().numpy().ravel()

        self.model.fit(X_np, y_np)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        X_np = x.cpu().detach().numpy()

        mean_np, std_np = self.model.predict(X_np, return_std=True)

        variance_np = std_np**2

        mean_tensor = torch.from_numpy(mean_np).float().unsqueeze(-1)
        var_tensor = torch.from_numpy(variance_np).float().unsqueeze(-1)

        return mean_tensor, var_tensor


class SklearnModelWrapper(gpytorch.models.ExactGP):

    def __init__(self, surrogate_model: BaseSurrogateModel):
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        super().__init__(None, None, likelihood)

        self.surrogate_model = surrogate_model
        self._is_fitted = False

        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.RBFKernel()

        self._batch_shape = torch.Size([])

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)

    @property
    def batch_shape(self):
        """Return batch_shape for ModelListGP compatibility"""
        return self._batch_shape

    @property
    def num_outputs(self) -> int:
        """Expose the single-output model contract required by BoTorch."""
        return 1

    def posterior(self, X, output_indices=None, observation_noise=False, posterior_transform=None):
        """
        Override the posterior method to use our sklearn model for predictions.
        This is what acquisition functions will call.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling posterior")

        if X.dim() == 3:
            batch_size, q, d = X.shape
            X_2d = X.view(-1, d)
        elif X.dim() == 2:
            batch_size = None
            q = X.shape[0]
            d = X.shape[1]
            X_2d = X
        else:
            raise ValueError(f"Unsupported input shape: {X.shape}")

        with torch.no_grad():
            mean, variance = self.surrogate_model.predict(X_2d)

        if X.device != mean.device:
            mean = mean.to(X.device)
            variance = variance.to(X.device)
        mean = mean.to(X.dtype)
        variance = variance.to(X.dtype)

        from gpytorch.distributions import MultivariateNormal
        from linear_operator.operators import DiagLinearOperator

        variance = torch.clamp(variance, min=1e-6)

        if batch_size is not None:
            mean = mean.view(batch_size, q, 1)
            variance = variance.view(batch_size, q, 1)
            mean_squeezed = mean.squeeze(-1)
            var_squeezed = variance.squeeze(-1)
        else:
            mean_squeezed = mean.squeeze(-1)
            var_squeezed = variance.squeeze(-1)

        covar = DiagLinearOperator(var_squeezed)

        mvn = MultivariateNormal(mean_squeezed, covar)

        if posterior_transform is not None:
            mvn = posterior_transform(mvn)

        from botorch.posteriors.gpytorch import GPyTorchPosterior

        return GPyTorchPosterior(mvn)

    def fit_surrogate(self, train_x: torch.Tensor, train_y: torch.Tensor):
        """Fit the underlying surrogate model"""
        self.surrogate_model.fit(train_x, train_y)
        self._is_fitted = True
