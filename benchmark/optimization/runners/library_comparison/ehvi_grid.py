"""Exact trilinear lookup of 3D single-box HVI inside native MC inclusion-exclusion."""
import numpy as np
import torch
from botorch.utils.multi_objective.pareto import is_non_dominated

def use_grid(acq, outcomes):
    front=outcomes[is_non_dominated(outcomes)].detach().cpu().numpy()
    ref=acq.ref_point.detach().cpu().numpy()
    # Pareto points touching the reference in any dimension enclose zero volume.
    front=front[(front>ref).all(axis=1)]
    axes=[]
    for k in range(3):
        edges=np.unique(np.r_[ref[k],front[:,k]])
        axes.append(np.r_[edges,edges[-1]+max(1,edges[-1]-edges[0])])
    volume=np.ones(tuple(len(a)-1 for a in axes),dtype=float)
    for y in front:
        i,j,k=[np.searchsorted(a,y[d]) for d,a in enumerate(axes)]
        volume[:i,:j,:k]=0
    for k,a in enumerate(axes):
        shape=[1,1,1]; shape[k]=-1
        volume*=np.diff(a).reshape(shape)
    table=np.pad(volume,((1,0),)*3).cumsum(axis=0).cumsum(axis=1).cumsum(axis=2)
    axes=[torch.as_tensor(a,device=outcomes.device,dtype=outcomes.dtype) for a in axes]
    table=torch.as_tensor(table,device=outcomes.device,dtype=outcomes.dtype)
    native=acq._compute_qehvi
    checked=set()
    def compute(samples,X=None):
        # Pre-bucketize each sampled outcome once; the subset minimum in each
        # dimension selects one of these coordinates, hence one of its buckets.
        obj=acq.objective(samples,X=X)
        q=obj.shape[-2]
        fractions=[];indices=[]
        for k,a in enumerate(axes):
            v=obj[...,k].clamp_min(a[0]).contiguous()
            pos=(torch.searchsorted(a,v,right=True)-1).clamp(0,len(a)-2)
            indices.append(pos)
            fractions.append((v-a[pos])/(a[pos+1]-a[pos]))
        result=torch.zeros(obj.shape[:-2],dtype=obj.dtype,device=obj.device)
        subsets=acq.compute_q_subset_indices(q,device=obj.device)
        for size in range(1,q+1):
            sub=subsets['q_choose_'+str(size)]
            span=(*obj.shape[:-2],*sub.shape)
            index=[];weight=[]
            for k in range(3):
                parents=obj[...,k].index_select(-1,sub.flatten()).reshape(span).argmin(dim=-1)
                winners=sub.expand(*obj.shape[:-2],*sub.shape).gather(-1,parents[...,None]).squeeze(-1)
                index.append(indices[k].gather(-1,winners));weight.append(fractions[k].gather(-1,winners))
            x,y,z=index;u,v,w=weight
            def xy(dx,dy):
                return torch.lerp(table[x+dx,y+dy,z],table[x+dx,y+dy,z+1],w)
            volumes=torch.lerp(torch.lerp(xy(0,0),xy(1,0),u),torch.lerp(xy(0,1),xy(1,1),u),v)
            result+=((-1)**(size+1))*volumes.sum(-1)
        value=result.mean(0)
        if q not in checked:
            for i in range(min(3, samples.shape[1])):
                observed = None if X is None else X[i:i+1]
                chunks = samples[:,i:i+1].split(64, dim=0)
                oracle = sum(native(part, X=observed) * len(part) for part in chunks) / len(samples)
                torch.testing.assert_close(value[i:i+1], oracle, rtol=1e-7, atol=1e-10)
            checked.add(q)
        return value
    acq._compute_qehvi=compute
