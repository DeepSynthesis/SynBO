"""Exact cached posterior for evaluating SynBO on enumerated factor libraries.

Fit SynBO's HCGP surrogate on descriptor vectors. During discrete acquisition,
replace repeated evaluations of a block covariance between the same two levels
with a table lookup. BoTorch still evaluates joint qLogEI on every candidate.
"""
from math import comb
from pathlib import Path

from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.acq_function import EIAcquisitionFunction
from synbo.algorithm.bo_core import BayesianOptimizer


class FiniteHCPosterior(Model):
    @property
    def num_outputs(self):
        return 1

    @property
    def batch_shape(self):
        return torch.Size()

    def __init__(self, model, codes, levels, selected, device):
        super().__init__()
        kernel=model.covar_module.base_kernel
        assert kernel.max_order==2
        self.codes=torch.as_tensor(codes,device=device)
        self.tables=[]
        for table,component in zip(levels,kernel.component_kernels):
            # forward() bypasses active_dims because table already is this block.
            local=torch.as_tensor(table,dtype=torch.double)
            self.tables.append(component.forward(local,local).to_dense().to(device))
        self.coefficients=(model.covar_module.outputscale * kernel.order_masses).to(device)
        self._condition_on_observations(model, selected, device)

    def _condition_on_observations(self, model, selected, device):
        train=self.codes[selected]
        prior=self.cov(train[:,None,:],train[None,:,:])
        noise=model.likelihood.noise.item()
        chol=torch.linalg.cholesky(prior+torch.eye(len(train),dtype=torch.double,device=device)*noise)
        constant=model.mean_module.constant.item()
        targets=model.train_targets.to(device)
        weights=torch.cholesky_solve((targets-constant)[:,None],chol).squeeze(-1)
        self.marginals=torch.empty(len(self.codes),dtype=torch.double,device=device)
        self.solved=torch.empty((len(self.codes),len(selected)),dtype=torch.double,device=device)
        self.scale=model.outcome_transform.stdvs.item()
        shift=model.outcome_transform.means.item()
        for begin in range(0,len(self.codes),4096):
            sl=slice(begin,begin+4096)
            cross=self.cov(self.codes[sl,None,:],train[None,:,:])
            self.marginals[sl]=(cross@weights+constant)*self.scale+shift
            self.solved[sl]=torch.linalg.solve_triangular(chol,cross.T,upper=False).T

    def cov(self,left,right):
        linear=pair=0.
        for i,table in enumerate(self.tables):
            k=table[left[...,i],right[...,i]]
            pair=pair+linear*k
            linear=linear+k
        d=len(self.tables)
        return (self.coefficients[0]/d)*linear+(self.coefficients[1]/comb(d,2))*pair

    def posterior(self,X,**kwargs):
        ids=X[...,0].long()
        codes=self.codes[ids]
        factors=self.solved[ids]
        covariance=self.cov(codes.unsqueeze(-2),codes.unsqueeze(-3)) - factors@factors.transpose(-2,-1)
        distribution=MultivariateNormal(self.marginals[ids],DenseLinearOperator(covariance*self.scale**2))
        return GPyTorchPosterior(distribution)


def descriptors(task, rows):
    return np.column_stack([arr[task['codes'][rows,j]] for j,arr in enumerate(task['arrays'])])


def validate(native, cached, task, available, seed, device):
    # Check the joint posterior, including off-diagonal covariance within batches.
    rng=np.random.default_rng(seed)
    q = min(5, len(available))
    ids = rng.choice(available, size=(min(5, len(available) // q), q), replace=False)
    x=descriptors(task,ids.ravel()).reshape(*ids.shape,-1)
    p=native.posterior(torch.as_tensor(x,dtype=torch.double))
    q=cached.posterior(torch.as_tensor(ids[...,None],device=device,dtype=torch.double))
    torch.testing.assert_close(q.mean.cpu(),p.mean,atol=5e-7,rtol=5e-6)
    torch.testing.assert_close(q.mvn.covariance_matrix.cpu(),p.mvn.covariance_matrix,atol=5e-7,rtol=5e-6)


def propose(task, selected, seed, folder:Path, device, batch_size=5):
    from synbo.algorithm.sg_model import HCGPSurrogateModel
    from finite_std_attainment import native_fit_retries

    dims=[a.shape[1] for a in task['arrays']]
    engine=BayesianOptimizer(random_seed=seed,sg_model='HCGP',acq_func='EI',
                             device=torch.device('cpu'),inter_order=2,progress_level=0,save_dir=folder)
    surrogate=HCGPSurrogateModel(device=torch.device('cpu'),num_dims=sum(dims),descriptor_dims=dims,max_order=2)
    previous=engine._load_warmup()
    if previous:
        surrogate.set_init_hparam(previous[0])
    x=torch.as_tensor(descriptors(task,selected),dtype=torch.double)
    y=torch.as_tensor(standardize_outcomes(task['outcomes'][selected]),dtype=torch.double)
    surrogate._geometry = LibraryGeometry.from_codes(task['arrays'], task['codes'])
    with native_fit_retries(folder, len(selected)):
        surrogate.fit(x,y)
    remain=remaining_candidates(len(task['codes']), selected, seed)
    with torch.no_grad():
        cache=FiniteHCPosterior(surrogate.model,task['codes'],task['arrays'],selected,device)
        validate(surrogate.model,cache,task,remain,seed+len(selected),device)
        sampler=SobolQMCNormalSampler(torch.Size([128]),seed=seed)
        acquisition=EIAcquisitionFunction(cache,sampler,y.to(device),device)
        best,_=acquisition.optimize_acqf_discrete(batch_size,torch.as_tensor(remain[:,None],device=device,dtype=torch.double),
                                                  max_batch_size=2048)
    engine._save_warmup([surrogate.hparam_state_dict()])
    return best.flatten().long().cpu().tolist()
