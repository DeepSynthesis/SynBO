"""Evaluate the native qLogEHVI formula once per distinct cell edge.

The three independent coordinate widths depend only on (lower, upper) in
their own dimension. Many Pareto cells reuse the same edges. Re-index the
widths back onto the original unchanged cells before inclusion-exclusion.
"""
import torch
from botorch.utils.safe_math import logdiffexp, logmeanexp, logplusexp, logsumexp


def shared_edge_log_qehvi(self,samples,X=None):
    obj=self.objective(samples,X=X)
    assert obj.ndim==4 and obj.shape[-1]==3 and self.constraints is None
    if not hasattr(self,'edge_maps'):
        self.edge_maps=[]
        for k in range(3):
            bounds=torch.stack((self.cell_lower_bounds[:,k],self.cell_upper_bounds[:,k].clamp_max(1e10)),dim=-1)
            pairs,cell_to_edge=torch.unique(bounds,dim=0,return_inverse=True)
            lower,edge_to_lower=torch.unique(pairs[:,0].contiguous(),return_inverse=True)
            self.edge_maps.append((lower,edge_to_lower,(pairs[:,1]-pairs[:,0]).log(),cell_to_edge))
    n,b,q,_=obj.shape
    subset_indices=self.compute_q_subset_indices(q_out=q,device=obj.device)
    # [samples, candidates, unique lower bounds, q]
    improvements=[self._log_smooth_relu(obj[...,k].unsqueeze(-2)-lower[:,None])
                  for k,(lower,_,_,_) in enumerate(self.edge_maps)]
    shape=(n,b,self.cell_lower_bounds.shape[-2])
    odds=torch.full(shape,-torch.inf,device=obj.device,dtype=obj.dtype)
    evens=torch.full_like(odds,-torch.inf)
    for size in range(1,q+1):
        subset=subset_indices[f'q_choose_{size}']
        volume=None
        for imp,(_,edge_to_lower,width,cell_to_edge) in zip(improvements,self.edge_maps):
            log_improvement=imp.index_select(-1,subset.flatten()).reshape(*imp.shape[:-1],*subset.shape)
            log_improvement=self._smooth_min(log_improvement,dim=-1)
            log_length=self._smooth_minimum(log_improvement.index_select(-2,edge_to_lower),width[:,None])
            by_cell=log_length.index_select(-2,cell_to_edge)
            volume=by_cell if volume is None else volume+by_cell
        terms=logsumexp(volume,dim=-1)
        if size%2:
            odds=logplusexp(odds,terms)
        else:
            evens=logplusexp(evens,terms)
    return logmeanexp(logsumexp(logdiffexp(log_a=evens,log_b=odds),dim=-1),dim=0)
