"""Full-pool acquisition for the SynBO standard ARD Matérn GP."""
from contextlib import contextmanager
from math import sqrt
import os
from unittest.mock import patch

from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models.model import Model
from botorch.sampling.normal import SobolQMCNormalSampler
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from dye_cell_lookup import shared_edge_log_qehvi
from finite_hc_attainment import FiniteHCPosterior, descriptors, validate
from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.acq_function import EHVIAcquisitionFunction, EIAcquisitionFunction
from synbo.algorithm.sg_model import GPSurrogateModel


class StandardPosterior(FiniteHCPosterior):
    """Look up squared distances between levels, then apply one joint Matérn kernel."""

    def __init__(self, model, codes, levels, selected, device):
        Model.__init__(self)
        kernel = model.covar_module.base_kernel
        assert kernel.nu == 2.5
        self.codes = torch.as_tensor(codes, device=device)
        self.tables = []
        scales = kernel.lengthscale.view(-1).split([block.shape[1] for block in levels])
        for block, scale in zip(levels, scales):
            features = torch.as_tensor(block, dtype=torch.double, device=device) / scale.to(device)
            distances = torch.cdist(features, features).square()
            distances.fill_diagonal_(0)
            self.tables.append(distances)
        self.outputscale = model.covar_module.outputscale.to(device)
        self._condition_on_observations(model, selected, device)

    def cov(self, left, right):
        squared = sum(table[left[..., i], right[..., i]] for i, table in enumerate(self.tables))
        radius = squared.sqrt() * sqrt(5)
        return self.outputscale * (1 + radius + (5 / 3) * squared) * (-radius).exp()


def propose(task, selected, seed, folder, device, batch_size=5):
    # bo_core fits a fresh native GPSurrogateModel for every standard-GP batch.
    cpu = torch.device('cpu')
    x = torch.as_tensor(descriptors(task, selected), dtype=torch.double)
    y = torch.as_tensor(standardize_outcomes(task['outcomes'][selected]), dtype=torch.double)
    surrogate = GPSurrogateModel(num_dims=x.shape[-1], device=cpu)
    surrogate._geometry = task.get("prior_geometry") or LibraryGeometry.from_codes(task['arrays'], task['codes'])
    with native_fit_retries(folder, len(selected)):
        surrogate.fit(x, y)
    remaining = remaining_candidates(len(task['codes']), selected, seed)
    with torch.no_grad():
        posterior = StandardPosterior(surrogate.model, task['codes'], task['arrays'], selected, device)
        sampler = SobolQMCNormalSampler(torch.Size([128]), seed=seed)
        try:
            validate(surrogate.model, posterior, task, np.sort(remaining), seed + len(selected), device)
        except AssertionError:
            # Use native descriptor-space acquisition if the lookup loses precision.
            acquisition = EIAcquisitionFunction(surrogate.model, sampler, y, cpu)
            choices = torch.as_tensor(descriptors(task, remaining), dtype=torch.double)
            best, _ = acquisition.optimize_acqf_discrete(batch_size, choices, max_batch_size=512)
            available = np.ones(len(remaining), dtype=bool)
            chosen = []
            for sample in best:
                index = np.flatnonzero(available & (choices == sample).all(dim=1).numpy())[0]
                available[index] = False
                chosen.append(int(remaining[index]))
            return chosen
        acquisition = EIAcquisitionFunction(posterior, sampler, y.to(device), device)
        choices = torch.as_tensor(remaining[:, None], device=device, dtype=torch.double)
        best, _ = acquisition.optimize_acqf_discrete(batch_size, choices, max_batch_size=2048)
    return best.flatten().long().cpu().tolist()


@contextmanager
def native_fit_retries(folder, count):
    """Allow additional native prior restarts if all five default fit attempts fail."""
    def fit(mll):
        try:
            return fit_gpytorch_mll(mll)
        except ModelFittingError:
            with (folder / 'fit_retries.txt').open('a') as log:
                log.write(f'{count} observations: native fit exhausted default attempts, retrying with up to 30.\n')
            return fit_gpytorch_mll(mll, max_attempts=30)

    with patch('synbo.algorithm.sg_model.fit_gpytorch_mll', fit):
        yield


@contextmanager
def bounded_ehvi():
    """Chunk full candidate enumeration and cross-check the exact shared-edge expression."""
    native_choice = EHVIAcquisitionFunction.optimize_acqf_discrete
    native_areas = qLogExpectedHypervolumeImprovement._compute_log_qehvi

    def bounded(acquisition, q, choices, max_batch_size, **kwargs):
        cells = acquisition.acquisition_function.cell_lower_bounds.shape[-2]
        budget = int(os.environ.get('SYNBO_EHVI_CELL_BUDGET', '24000'))
        chunk = max(1, min(max_batch_size, budget // max(1, cells)))
        return native_choice(acquisition, q, choices, max_batch_size=chunk, **kwargs)

    def checked_areas(acquisition, samples, X=None):
        value = shared_edge_log_qehvi(acquisition, samples, X)
        q = samples.shape[-2]
        if not hasattr(acquisition, 'checked_q'):
            acquisition.checked_q = set()
        if q not in acquisition.checked_q:
            reference = native_areas(acquisition, samples[:, :1], X=X[:1] if X is not None else None)
            torch.testing.assert_close(value[:1], reference, rtol=1e-8, atol=1e-9)
            acquisition.checked_q.add(q)
        return value

    with patch.object(EHVIAcquisitionFunction, 'optimize_acqf_discrete', bounded), \
            patch.object(qLogExpectedHypervolumeImprovement, '_compute_log_qehvi', checked_areas):
        yield
