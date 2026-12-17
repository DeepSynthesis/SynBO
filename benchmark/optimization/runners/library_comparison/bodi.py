"""Descriptor-weighted BODi, with finite-pool caching of training cross-covariances."""
from common import *
import torch
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator
from botorch.acquisition import qLogExpectedImprovement
from botorch.sampling import SobolQMCNormalSampler
from botorch.optim import optimize_acqf_discrete
import run_bodi as ref
from run_bodi_descriptors import distance_tables,DESCRIPTOR_WEIGHT

class Posterior(Model):
    num_outputs=1
    batch_shape=torch.Size()
    def __init__(self,model,x,ids):
        super().__init__()
        self.scale=model.covar_module.outputscale.to(x)
        self.x=(x-x[ids].mean(0))/model.covar_module.base_kernel.lengthscale.to(x)
        train=self.x[ids];mu=model.mean_module.constant.to(x)
        train_cov=self.kernel(torch.cdist(train,train).square())
        train_cov.diagonal().fill_(self.scale)
        train_cov.diagonal().add_(model.likelihood.noise.item())
        l=torch.linalg.cholesky(train_cov)
        cross=self.kernel(torch.cdist(self.x,train).square())
        self.v=torch.linalg.solve_triangular(l,cross.T,upper=False).T.contiguous()
        self.mu=mu+cross@torch.cholesky_solve((model.train_targets.to(x)-mu)[:,None],l).flatten()
        self.column={}
    def kernel(self,squared):
        r=(5*squared).sqrt()
        return self.scale*(1+r+5*squared/3)*torch.exp(-r)
    def posterior(self,X,**kwargs):
        ids=X[...,0].long()
        # BoTorch appends the shared pending batch after the trial candidate.
        q=ids.shape[-1];out=self.scale.expand(*ids.shape,q).clone()
        for j in range(1,q):
            anchor=int(ids[0,j]); assert torch.all(ids[:,j]==anchor)
            if anchor not in self.column:
                self.column[anchor]=self.kernel((self.x-self.x[anchor]).square().sum(-1))
            for k in range(j):
                out[:,j,k]=out[:,k,j]=self.column[anchor][ids[:,k]]
        v=self.v[ids]
        return GPyTorchPosterior(MultivariateNormal(self.mu[ids],DenseLinearOperator(out-v@v.transpose(-1,-2))))

def build(t,method,seed,path):
    device=torch.device('cuda:0')
    tables,_=distance_tables(t.blocks,DESCRIPTOR_WEIGHT)
    tables=[torch.as_tensor(tab,device=device) for tab in tables]
    codes=torch.as_tensor(t.codes,device=device)
    counts=[len(b) for b in t.blocks]
    def propose(ids):
        batch_seed=10000*seed+len(ids)//t.batch_size
        anchors=torch.as_tensor(ref.sample_dictionary(counts,batch_seed),device=device)
        x=torch.zeros((t.n,ref.DICTIONARY_SIZE),dtype=torch.double,device=device)
        for j,tab in enumerate(tables):
            x+=tab[codes[:,j,None],anchors[None,:,j]]
        x/=len(tables)
        y=torch.as_tensor(t.score[ids],dtype=torch.double)
        model,best=ref.fit_model(x[ids].cpu(),y)
        pool=np.setdiff1d(np.arange(t.n),ids)
        with torch.no_grad():
            cache=Posterior(model,x,ids)
            check=torch.as_tensor(pool[:5,None],device=device)
            pn=model.posterior(x[check].cpu())
            pc=cache.posterior(check[...,None])
            torch.testing.assert_close(pc.mean.cpu(),pn.mean,atol=2e-6,rtol=1e-5)
            joint=torch.cat([check,torch.as_tensor(pool[5:9],device=device).expand(5,4)],dim=1)
            native=model.posterior(x[joint].cpu()); cached=cache.posterior(joint[...,None])
            torch.testing.assert_close(cached.mvn.covariance_matrix.cpu(),native.mvn.covariance_matrix,atol=2e-6,rtol=1e-5)
            cache.column.clear()
            samp=SobolQMCNormalSampler(torch.Size([ref.SOBOL_SAMPLES]),seed=batch_seed)
            acq=qLogExpectedImprovement(cache,best_f=best.to(device),sampler=samp)
            chosen,_=optimize_acqf_discrete(acq,q=t.batch_size,choices=torch.as_tensor(pool[:,None],dtype=torch.double,device=device),max_batch_size=2048,unique=True)
        return chosen.flatten().int().cpu().tolist()
    return propose
if __name__=='__main__':
    torch.set_num_threads(1)
    loop(build)
