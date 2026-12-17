import numpy as np
from synbo.algorithm.geometry import LibraryGeometry
from synbo.algorithm.outcome import standardize_outcomes
import torch
import gpytorch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from synbo.algorithm.sg_model import GPSurrogateModel
from finite_std_attainment import native_fit_retries
from run_full_library_attainment import synbo_blocks

def make_greedy(t,seed,path):
    blocks = [np.ascontiguousarray(b, dtype=float) for b in t.blocks] if getattr(t, "scaled", False) else synbo_blocks(t.blocks)
    geometry = LibraryGeometry.from_codes(blocks, t.codes)
    def propose(ids):
        pool=np.setdiff1d(np.arange(t.n),ids)
        x=np.column_stack([b[t.codes[ids,k]] for k,b in enumerate(blocks)])
        y_scaled = standardize_outcomes(t.y[ids])
        utilities=[]
        for j in range(t.y.shape[1]):
            y=torch.as_tensor(y_scaled[:,j:j+1],dtype=torch.double)
            fit=GPSurrogateModel(num_dims=x.shape[1],device='cpu')
            fit._geometry = geometry
            with native_fit_retries(path,len(ids)):
                fit.fit(torch.as_tensor(x),y)
            with torch.no_grad():
                model=fit.model
                ref=model.posterior(torch.tensor(t_feature(blocks,t.codes[pool[:8]]))).mean.numpy().flatten()
                ker=model.covar_module.base_kernel
                scales=np.split(ker.lengthscale.numpy().ravel(),np.cumsum([b.shape[1] for b in blocks])[:-1])
                tables=[cdist(b/s,b/s,'sqeuclidean') for b,s in zip(blocks,scales)]
                def cross(rows):
                    dist=sum(tab[t.codes[rows,k,None],t.codes[ids,k][None,:]] for k,tab in enumerate(tables))
                    r=np.sqrt(5*dist)
                    return model.covar_module.outputscale.item()*(1+r+5*dist/3)*np.exp(-r)
                gram=cross(ids);gram.flat[::len(ids)+1]+=model.likelihood.noise.item()
                constant=model.mean_module.constant.item()
                alpha=np.linalg.solve(gram,model.train_targets.numpy()-constant)
                mu=np.concatenate([cross(pool[n:n+4096])@alpha+constant for n in range(0,len(pool),4096)])
                mu=mu*model.outcome_transform.stdvs.item()+model.outcome_transform.means.item()
                if not np.allclose(mu[:8],ref,atol=2e-6,rtol=2e-5):
                    # Ill-conditioned lengthscales can make the distance-table
                    # posterior disagree with the fitted GP. Rank its native means.
                    with gpytorch.settings.skip_posterior_variances():
                        mu = np.concatenate([
                            model.posterior(torch.as_tensor(t_feature(blocks, t.codes[rows]))).mean.numpy().ravel()
                            for rows in np.array_split(pool, (len(pool) + 511) // 512)
                        ])
            utilities.append(rankdata(-mu if j==1 else mu))
        return pool[np.argsort(-np.mean(utilities,axis=0),kind='stable')[:t.batch_size]]
    return propose

def t_feature(blocks,codes):
    return np.column_stack([b[codes[:,k]] for k,b in enumerate(blocks)])
