from common import *
from contextlib import nullcontext
import time
import torch

def build(t,method,seed,path):
    if method=='tabpfn':
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        sys.path.insert(0,str(BASE/'datasets/tabpfn_v2_bo'))
        from run_benchmark import expected_improvement,N_ESTIMATORS,CHUNK_SIZE
        x=t.features(slice(None))
        model=TabPFNRegressor.create_default_for_version(ModelVersion.V2,device='cuda:0',n_estimators=N_ESTIMATORS,
                    random_state=seed,ignore_pretraining_limits=x.shape[1]>500)
        rng=np.random.default_rng(seed)
        def propose(ids):
            pool=rng.permutation(np.setdiff1d(np.arange(t.n),ids))
            y=t.score[ids]
            if np.ptp(y)==0:
                # The reference breaks ties with the seeded permutation above.
                values=np.zeros(len(pool))
            else:
                values=expected_improvement(model,x[ids],y,x[pool],CHUNK_SIZE)
            return pool[np.argsort(-values,kind='stable')[:5]]
        return propose
    import run_full_library_attainment as old
    from finite_std_attainment import bounded_ehvi,native_fit_retries
    if t.name=='dye_lasers' and os.environ.get('SYNBO_DYE_FUSED')=='1':
        import finite_std_attainment
        from fused_logehvi import evaluate
        finite_std_attainment.shared_edge_log_qehvi=evaluate
    device=torch.device('cuda:0')
    old.MODEL='GP' if method=='std' else 'HCGP';old.DEVICE=device
    task=dict(codes=t.codes,arrays=old.synbo_blocks(t.blocks),outcomes=t.y)
    weights=path/'hcgp_warm_start.pt'
    # This policy is refit/replayed from the initial design on worker restarts.
    if weights.exists() and method=='synbo':weights.unlink()
    def propose(ids):
        torch.manual_seed(seed)
        if t.name=='dye_lasers':
            with bounded_ehvi() if method=='synbo' else nullcontext():
                return old.dye_step(task,ids,seed,path,batch_size=t.batch_size)
        if method=='std':
            from finite_std_attainment import propose as step
        else:
            from finite_hc_attainment import propose as step
        return step(task,ids,seed,path,device,batch_size=t.batch_size)
    return propose

if __name__=='__main__':
    torch.set_num_threads(1)
    loop(build)
