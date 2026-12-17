"""Full-library SynBO attainment, 50 fixed starts, q=5 and 200 experiments."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import torch

from synbo.algorithm.geometry import LibraryGeometry, remaining_candidates
from synbo.algorithm.outcome import standardize_outcomes
from synbo.algorithm.bo_core import BayesianOptimizer
from synbo.descriptor.desc_proc import _identity_width
from synbo.descriptor.spoc_desc import SPOCDescriptor

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parent / 'datasets'
MODEL = os.environ.get('SYNBO_FULL_LIBRARY_MODEL', 'HCGP')
if MODEL == 'CombGP':
    MODEL = 'HCGP'
RESULT_NAMES = {'HCGP': 'full_library_top005_batch5_20261121',
                'GP': 'full_library_std_top005_batch5_20261121'}
OUT = BASE / 'comparison_results' / RESULT_NAMES[MODEL]
DYE = 'dye_lasers'
KEYS = {'COF': ['linkerA','linkerB','net','interpenetration'],
        'TrpB': ['site183','site184','site227','site228'],
        DYE: ['frag_a','frag_b','frag_c']}
TARGETS = {'COF':['deliverable_capacity_vSTP_per_v'], 'TrpB':['fitness'],
           DYE:['peak_score','spectral_overlap','fluo_rate']}
BUDGET = 200
SIZE = 5
ROUNDS = 50


def write_json(file, obj):
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(file)


def make_features(name):
    path = DATA/name/f'{name}.csv'
    frame = pd.read_csv(path)
    metrics = TARGETS[name]
    outcomes = frame[metrics].to_numpy(dtype=float)
    if name == DYE:
        score = outcomes[:,0] * (1-outcomes[:,1]) * ((outcomes[:,2]+0.01)/2.01)
    else:
        score = outcomes[:,0]
    assert np.isfinite(outcomes).all() and not frame.duplicated(KEYS[name]).any()
    threshold = float(np.quantile(score,.995))
    starts = json.loads((DATA/name/'start_point.json').read_text())
    arrays, codes, policies = [], [], {}
    for k in KEYS[name]:
        values = frame[k].astype(str)
        levels = sorted(values.unique())
        if name == DYE:
            tab = pd.read_csv(DATA/name/'descriptors'/f'{k}_descriptors.csv',index_col='name').loc[levels]
            transformed = StandardScaler().fit_transform(tab)
            policies[k]='archived 16 physicochemical descriptors, z-score across levels'
        elif name == 'TrpB':
            smiles = [Chem.MolToSmiles(Chem.MolFromSequence(x)) for x in levels]
            calc = SPOCDescriptor(smiles,levels)
            calc.rdkit_descriptor()
            tab = pd.DataFrame(calc.desc_array,index=levels,columns=calc.desc_names)
            tab = tab.loc[:,np.isfinite(tab).all(axis=0) & (tab.nunique() > 1)]
            assert len(tab.drop_duplicates())==len(levels)
            transformed = MinMaxScaler().fit_transform(tab)
            policies[k]='RDKit descriptors of canonical free amino acids from MolFromSequence; finite nonconstant columns, min-max scaled'
        elif k == 'interpenetration':
            transformed = MinMaxScaler().fit_transform(np.array(levels,dtype=float)[:,None])
            policies[k]='numeric interpenetration degree, min-max scaled'
        else:
            tab = pd.read_csv(DATA/name/'descriptors'/f'{k}_onehot.csv',index_col='name').loc[levels]
            transformed = tab.to_numpy(dtype=float)
            policies[k]='categorical identity (one-hot); source uses linker/topology IDs'
        arrays.append(np.ascontiguousarray(transformed))
        codes.append(pd.Categorical(values,categories=levels).codes.astype(np.int64))
    codes=np.stack(codes,axis=1)
    return dict(name=name, frame=frame, arrays=arrays,codes=codes,outcomes=outcomes,score=score,
                threshold=threshold,starts=starts,policies=policies)


def synbo_blocks(blocks):
    """Normalize continuous level descriptors from frozen or fresh input tables.

    TrpB hybrid tables start with the residue identity, followed by continuous
    features. Preserve that identity even in historical min-max feature archives.
    """
    result = []
    for block in blocks:
        offset = _identity_width(block)
        continuous = block[:, offset:]
        if continuous.size and not (np.allclose(continuous.mean(axis=0), 0, atol=1e-12)
                                    and np.allclose(continuous.std(axis=0), 1, atol=1e-12)):
            continuous = StandardScaler().fit_transform(continuous)
        result.append(np.ascontiguousarray(np.column_stack((block[:, :offset], continuous))))
    return result


def initialize(name,gpu):
    global TASK, DEVICE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEVICE=torch.device('cuda',gpu)
    torch.cuda.set_device(DEVICE)
    TASK=make_features(name)
    TASK["arrays"] = synbo_blocks(TASK["arrays"])
    warnings.filterwarnings('ignore',message=r'Data \(outcome observations\) is not standardized.*')


def dye_step(t,ids,seed,folder,batch_size=SIZE):
    dims=[a.shape[1] for a in t['arrays']]
    x=np.column_stack([a[t['codes'][:,i]] for i,a in enumerate(t['arrays'])])
    remain=remaining_candidates(len(x), ids, seed)
    y=standardize_outcomes(t['outcomes'][ids])*np.array([1.,-1.,1.])
    settings=[dict(opt_direct=d,metric_weight=1.,opt_range=r) for d,r in zip(['max','min','max'],[[0,1],[0,1],[-.01,2.]])]
    bo=BayesianOptimizer(random_seed=seed,device=DEVICE,sg_model=MODEL,acq_func='EHVI',
                         accuracy='tiny',inter_order=2,progress_level=0,save_dir=folder)
    bo._geometry = LibraryGeometry.from_codes(t['arrays'], t['codes'])
    if MODEL == 'GP':
        from finite_std_attainment import bounded_ehvi, native_fit_retries
        with bounded_ehvi(), native_fit_retries(folder, len(ids)):
            best,*_=bo.optimize(x[ids],y,x[remain],settings,batch_size,dims)
    else:
        best,*_=bo.optimize(x[ids],y,x[remain],settings,batch_size,dims)
    byrow={row.tobytes():int(i) for i,row in zip(remain,x[remain])}
    return [byrow[row.tobytes()] for row in best]


def campaign(round_number):
    t=TASK
    name=t['name']
    folder=OUT/name/f'round_{round_number:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    trace=folder/'trajectory.csv'
    result=folder/'result.json'
    if result.exists():
        return json.loads(result.read_text())
    seed=198+round_number
    np.random.seed(seed)
    torch.manual_seed(seed)
    frame=t['frame']
    ids=t['starts'][f'round{round_number}'][:]
    assert len(ids)==SIZE and len(set(ids))==SIZE
    if trace.exists():
        ids=pd.read_csv(trace)['row'].astype(int).tolist()
    started=time.monotonic()
    while True:
        scores=t['score'][ids]
        hit=np.flatnonzero(scores>=t['threshold'])
        rows=frame.iloc[ids].copy()
        rows.insert(0,'row',ids)
        rows.insert(0,'experiment',np.arange(1,len(rows)+1))
        rows['batch_end']=((rows.experiment-1)//SIZE+1)*SIZE
        rows['attainment_score']=scores
        rows['best_score']=np.maximum.accumulate(scores)
        tmp=trace.with_suffix('.tmp')
        rows.to_csv(tmp,index=False)
        tmp.replace(trace)
        if hit.size or len(ids)>=BUDGET:
            break
        torch.manual_seed(seed)
        if name==DYE:
            batch=dye_step(t,ids,seed,folder)
        else:
            if MODEL == 'GP':
                from finite_std_attainment import propose
            else:
                from finite_hc_attainment import propose
            batch=propose(t,ids,seed,folder,DEVICE)
        assert len(batch)==SIZE and len(set(batch+ids))==len(batch)+len(ids)
        ids.extend(batch)
    out=dict(dataset=name,round=round_number,seed=seed,success=bool(hit.size),
             first_hit_position=int(hit[0]+1) if hit.size else None,experiments=len(ids),
             best_score=float(scores.max()),threshold=t['threshold'],seconds=time.monotonic()-started)
    write_json(result,out)
    return out


def main():
    name=sys.argv[1]
    task=make_features(name)
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'protocol.json',dict(
        dataset=name,axes=KEYS[name],targets=TARGETS[name],directions=['max','min','max'] if name==DYE else ['max'],
        input_descriptors=task['policies'],model_scaling='Z-score continuous columns over levels; raw 0/1 identity',
        lengthscale_prior_mean='Block level pairs (HCGP) or complete feasible candidate pairs (standard GP)',
        block_dims=[a.shape[1] for a in task['arrays']],
        rows=len(task['frame']),threshold=task['threshold'],qualifying=int((task['score']>=task['threshold']).sum()),
        threshold_rule='score >= linear 99.5th percentile of the full library; ties included',
        score='peak_score * (1 - spectral_overlap) * (fluo_rate + 0.01) / 2.01' if name==DYE else TARGETS[name][0],
        model='SynBO (std), GP with ARD Matern 5/2' if MODEL=='GP' else 'SynBO HCGP, order 2',acquisition='qLogEHVI (32 Sobol samples)' if name==DYE else 'qLogEI (128 Sobol samples)',
        rounds=ROUNDS,start_points='archived start_point.json, round1 through round50',batch_size=SIZE,
        max_experiments=BUDGET,experiment_count='full batch costs including 5 initial. Nonhits censored at 200.',
        data_sha256=hashlib.sha256((DATA/name/f'{name}.csv').read_bytes()).hexdigest()))
    gpus=[int(g) for g in os.environ['SYNBO_GPU_LIST'].split(',')]
    workers=int(os.environ.get('SYNBO_WORKERS_PER_GPU','2'))
    todo=[r for r in range(1,ROUNDS+1) if not (folder/f'round_{r:02d}'/'result.json').exists()]
    pools=[ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(name,g)) for g in gpus]
    try:
        futures=[pools[i%len(pools)].submit(campaign,r) for i,r in enumerate(todo)]
        for f in as_completed(futures):
            out=f.result()
            print(name,out['round'],out['experiments'],out['success'],flush=True)
    finally:
        for pool in pools: pool.shutdown()


if __name__=='__main__':
    main()
