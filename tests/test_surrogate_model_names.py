import pytest
import torch

from synbo.algorithm.bo_core import BayesianOptimizer
from synbo.algorithm.hc_kernel import HCKernel
from synbo.algorithm.sg_model import (
    AdditiveGPSurrogateModel,
    ANOVAGPSurrogateModel,
    BNNSurrogateModel,
    BayesianRidgeSurrogateModel,
    GPSurrogateModel,
    HCGPSurrogateModel,
    RFSurrogateModel,
)
from synbo.cli_config import BayesianOptimizationSettings


@pytest.mark.parametrize(
    ("name", "expected_class"),
    [
        ("GP", GPSurrogateModel),
        ("HCGP", HCGPSurrogateModel),
        ("additive_gp", AdditiveGPSurrogateModel),
        ("anova_gp", ANOVAGPSurrogateModel),
        ("RF", RFSurrogateModel),
        ("BNN", BNNSurrogateModel),
        ("BayesianRidge", BayesianRidgeSurrogateModel),
    ],
)
def test_surrogate_model_names(name, expected_class):
    bo = BayesianOptimizer(sg_model=name, progress_level=0)

    assert bo.sg_model_class is expected_class


def test_unknown_surrogate_model_lists_supported_names():
    with pytest.raises(ValueError, match="HCGP.*BayesianRidge"):
        BayesianOptimizer(sg_model="not-a-model", progress_level=0)


def test_cli_settings_default_and_supported_models():
    default_settings = BayesianOptimizationSettings()
    assert default_settings.sg_model == "HCGP"
    assert default_settings.inter_order == 2

    for model_name in ("HCGP", "GP", "additive_gp", "anova_gp", "RF", "BNN", "BayesianRidge"):
        settings = BayesianOptimizationSettings(sg_model=model_name)
        assert settings.sg_model == model_name


def test_hcgp_and_gp_surrogates_fit_and_predict_positive_variance():
    torch.manual_seed(0)
    train_x = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.2, 0.8, 0.3, 0.7],
        ],
        dtype=torch.double,
    )
    train_y = torch.tensor([[0.1], [0.4], [0.6], [0.9], [0.5], [0.3]], dtype=torch.double)
    test_x = torch.tensor([[0.25, 0.75, 0.25, 0.75], [0.8, 0.2, 0.9, 0.1]], dtype=torch.double)

    hcgp = HCGPSurrogateModel(
        num_dims=4,
        descriptor_dims=[2, 2],
        max_order=2,
        device=torch.device("cpu"),
    )
    hcgp.fit(train_x, train_y)
    assert isinstance(hcgp.model.covar_module.base_kernel, HCKernel)
    hcgp_post = hcgp.model.posterior(test_x)
    assert hcgp_post.mean.shape == (2, 1)
    assert hcgp_post.variance.shape == (2, 1)
    assert torch.all(hcgp_post.variance > 0)

    gp = GPSurrogateModel(num_dims=4, device=torch.device("cpu"))
    gp.fit(train_x, train_y)
    gp_post = gp.model.posterior(test_x)
    assert gp_post.mean.shape == (2, 1)
    assert gp_post.variance.shape == (2, 1)
    assert torch.all(gp_post.variance > 0)


def test_bnn_surrogate_fits_and_predicts_positive_variance():
    model = BNNSurrogateModel(
        num_dims=2,
        device="cpu",
        hidden_dim=4,
        num_steps=5,
        num_samples=8,
        random_seed=1,
    )
    train_x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    train_y = torch.tensor([[0.0], [1.0], [1.0], [2.0]], dtype=torch.double)

    model.fit(train_x, train_y)
    mean, variance = model.predict(train_x[:2])

    assert mean.shape == (2, 1)
    assert variance.shape == (2, 1)
    assert torch.all(variance > 0)
