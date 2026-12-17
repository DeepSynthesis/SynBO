from common import *
from contextlib import redirect_stdout
import pandas as pd

def ofat_class():
    sys.path.insert(0,str(REF))
    from batched_ofat import BatchedOFAT
    return BatchedOFAT

def gryffin_policy(t,seed):
    sys.path.insert(0,str(BASE/'baselines/gryffin'))
    sys.path.insert(0,str(REF))
    import gryffin_numerics,gryffin_exact_memo
    if not getattr(gryffin_policy,'fixed',False):
        gryffin_numerics.install();gryffin_exact_memo.install()
        if 'GRYFFIN_KERNEL_LIBRARY' in os.environ:
            import gryffin_categorical
            gryffin_categorical.install(os.environ['GRYFFIN_KERNEL_LIBRARY'])
        gryffin_policy.fixed=True
    from gryffin_core import DatasetConfig,build_category_descriptors,create_gryffin_config
    from gryffin import Gryffin
    from gryffin.observation_processor import param_dict_to_vector
    factors=t.meta['factors'];levels=t.meta['levels']
    tables={f:pd.DataFrame(b,index=lev) for f,b,lev in zip(factors,t.blocks,levels)}
    cats=build_category_descriptors(tables,factors,n_components=50)
    cfg=DatasetConfig(t.name,factors,['desc']*len(factors),['utility'],['max'],100,t.batch_size)
    gc=create_gryffin_config(pd.DataFrame(columns=['index']+factors),cats,cfg,random_seed=seed)
    gc['general']['num_cpus']=1
    opt=Gryffin(config_dict=gc)
    coded={tuple(row):i for i,row in enumerate(t.codes)}
    codebooks=[{str(level):i for i,level in enumerate(lev)} for lev in levels]
    def params(i):
        return {f:str(levels[j][t.codes[i,j]]) for j,f in enumerate(factors)}
    def propose(ids):
        obs=[dict(params(i),utility=float(t.score[i])) for i in ids]
        proposals=opt.recommend(observations=obs)
        chosen=[];seen=set(ids)
        for j,proposal in enumerate(proposals):
            row=coded[tuple(codebooks[k][str(proposal[f])] for k,f in enumerate(factors))]
            if row in seen:
                available=np.setdiff1d(np.arange(t.n),list(seen))
                # Native indexed domain follows categorical option ordering.
                opts=opt.config.param_options
                enc=[{str(v):k for k,v in enumerate(level)} for level in opts]
                mapped=[np.array([enc[k][str(v)] for v in lev]) for k,lev in enumerate(levels)]
                vectors=np.column_stack([a[t.codes[available,k]] for k,a in enumerate(mapped)]).astype(float)
                np.testing.assert_array_equal(vectors[0],param_dict_to_vector(params(available[0]),param_names=opt.config.param_names,param_options=opts,param_types=opt.config.param_types))
                values=np.asarray([opt.acquisition.eval_acquisition(v,j) for v in vectors]).ravel()
                if not np.isfinite(values).all(): raise ValueError('Nonfinite native Gryffin acquisition')
                row=int(available[np.argmin(values)])
            chosen.append(row);seen.add(row)
        return chosen
    return propose

def build(t,method,seed,path):
    if method=='gryffin':return gryffin_policy(t,seed)
    if method=='random':
        return lambda ids:np.random.choice(np.setdiff1d(np.arange(t.n),ids),t.batch_size,replace=False)
    if method=='ofat':
        policy=None
        def propose(ids):
            nonlocal policy
            values={i:float(t.score[i]) for i in ids}
            if policy is None:policy=ofat_class()(t.codes.tolist(),seed,ids,t.score[ids])
            else:policy.tell(values)
            return policy.ask(t.batch_size,values)
        return propose
    if method=='greedy':
        from greedy import make_greedy
        return make_greedy(t,seed,path)
    if method=='dragonfly':
        from dragon import make_dragon
        return make_dragon(t,seed)
    if method=='edbo':
        from edbo_policy import make_edbo
        return make_edbo(t,seed)
    raise KeyError(method)

def quiet_build(t,method,seed,path):
    stream=(path/'native.log').open('a',buffering=1)
    with redirect_stdout(stream):step=build(t,method,seed,path)
    def quiet(ids):
        with redirect_stdout(stream):return step(ids)
    return quiet

if __name__=='__main__':
    if sys.argv[1] in ['gryffin','greedy','edbo']:
        import torch
        torch.set_num_threads(1)
    loop(quiet_build)
