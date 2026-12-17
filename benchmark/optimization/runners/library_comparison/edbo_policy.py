"""Vendored EDBO+ GP fit and noiseless Sobol qEHVI on the actual candidate rows."""
from common import *
import torch
from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
from botorch.models import SingleTaskGP, ModelListGP
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.optim import optimize_acqf_discrete
from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
from sklearn.preprocessing import MinMaxScaler
sys.path.insert(0,str(BASE/'baselines/edboplus'))
from edbo.plus.model import build_and_optimize_model
from edbo.plus.utils import EDBOStandardScaler
from finite_std_attainment import StandardPosterior
from finite_hc_attainment import validate

def make_edbo(t,seed):
    device=torch.device(os.environ.get('EDBO_DEVICE','cpu'))
    def propose(ids):
        torch.manual_seed(seed);np.random.seed(seed)
        # The vendored run() returns the positive-priority rows in descending candidate-ID order.
        # The first step starts in native table order. Later known rows are sorted by candidate ID.
        q = t.batch_size
        train=sorted(ids) if len(ids)==q else sorted(ids[-q:],reverse=True)+sorted(ids[:-q],reverse=True)
        pool=np.setdiff1d(np.arange(t.n),ids)
        if len(ids)>q:pool=pool[::-1].copy()
        y=t.y[train].copy()
        if y.shape[1]>1:y[:,1]*=-1
        y=EDBOStandardScaler().fit_transform(y)
        yt=torch.as_tensor(y,dtype=torch.double)
        blocks=[MinMaxScaler().fit(b[t.codes[train,j]]).transform(b) for j,b in enumerate(t.blocks)]
        x=torch.as_tensor(np.column_stack([b[t.codes[train,j]] for j,b in enumerate(blocks)]))
        models=[]
        for j in range(y.shape[1]):
            gp,lik=build_and_optimize_model(x,yt[:,j:j+1])
            models.append(SingleTaskGP(train_X=x,train_Y=yt[:,j:j+1],covar_module=gp.covar_module,likelihood=lik).eval())
        ref=yt.min(dim=0).values.to(device)
        partition=NondominatedPartitioning(ref_point=ref,Y=yt.to(device))
        with torch.no_grad():
            if y.shape[1]==1:
                model=StandardPosterior(models[0],t.codes,blocks,train,device)
                validate(models[0],model,dict(arrays=blocks,codes=t.codes),pool,seed+len(ids),device)
                choices=torch.as_tensor(pool[:,None],dtype=torch.double,device=device)
            else:
                model=ModelListGP(*models).to(device)
                candidates=np.column_stack([b[t.codes[pool,j]] for j,b in enumerate(blocks)])
                choices=torch.as_tensor(candidates,dtype=torch.double,device=device)
            sampler=SobolQMCNormalSampler(torch.Size([64 if t.n>100000 else 512]),seed=seed)
            acq=qExpectedHypervolumeImprovement(model,ref_point=ref,partitioning=partition,sampler=sampler)
            cells=acq.cell_lower_bounds.shape[-2]
            if y.shape[1]==3:
                from ehvi_grid import use_grid
                use_grid(acq,yt.to(device))
            chunk=2048 if y.shape[1]==1 else 64
            best,_=optimize_acqf_discrete(acq,q=q,choices=choices,unique=True,max_batch_size=chunk)
            if y.shape[1]==1:chosen=best.flatten().long().cpu().tolist()
            else:
                lookup={v.tobytes():i for i,v in zip(pool,candidates)}
                chosen=[lookup[v.tobytes()] for v in best.cpu().numpy()]
        return sorted(chosen,reverse=True)
    return propose
