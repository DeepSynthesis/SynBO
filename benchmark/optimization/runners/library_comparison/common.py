"""Shared finite-library experiment ledger; compatible with the native method environments."""
from pathlib import Path
import fcntl
import json
import os
import random
import sys
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent
BASE = TARGET.parent
ROOT = BASE / 'comparison_results/library_top005_100x100_batch5_20261122'
DATA = BASE.parent / 'datasets'
REF = HERE / 'reference'
sys.path.insert(0,str(TARGET))

def dump(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
    tmp.replace(path)

def prepare(batch_size=5, dye_thresholds=False):
    import run_full_library_attainment as old
    for name in ['TrpB','dye_lasers']:
        t=old.make_features(name)
        path=ROOT/'inputs'/name
        path.mkdir(parents=True,exist_ok=True)
        n=len(t['score'])
        starts=[np.random.default_rng(seed).permutation(n)[:batch_size].tolist() for seed in range(1,101)]
        assert len(set(tuple(sorted(s)) for s in starts))==100
        np.savez(path/'inputs.npz',codes=t['codes'],score=t['score'],outcomes=t['outcomes'],
                 **{'block%d'%i:b for i,b in enumerate(t['arrays'])})
        meta=dict(starts=starts,threshold=t['threshold'],factors=old.KEYS[name],
                  objectives=old.TARGETS[name],levels=[sorted(t['frame'][k].astype(str).unique().tolist()) for k in old.KEYS[name]],
                  descriptors=t['policies'],rows=n,qualifying=int((t['score']>=t['threshold']).sum()))
        if name == 'dye_lasers' and dye_thresholds:
            peak, overlap, rate = t['outcomes'].T
            meta.update(target='simultaneous_thresholds', qualifying=int(((peak > .67) & (overlap < .2) & (rate > .16)).sum()))
            del meta['threshold']
        dump(path/'design.json',meta)

class Task:
    def __init__(self,name):
        self.name=name
        path=ROOT/'inputs'/name
        self.meta=json.loads((path/'design.json').read_text())
        with np.load(path/'inputs.npz',allow_pickle=False) as z:
            self.codes=z['codes'];self.score=z['score'];self.y=z['outcomes']
            self.blocks=[z['block%d'%i] for i in range(self.codes.shape[1])]
        self.n=len(self.score)
        self.batch_size = len(self.meta['starts'][0])
        if self.meta.get('target') == 'simultaneous_thresholds':
            peak, overlap, rate = self.y.T
            self.eligible = (peak > .67) & (overlap < .2) & (rate > .16)
        else:
            self.eligible = self.score >= self.meta['threshold']
    def features(self, ids):
        return np.column_stack([b[self.codes[ids,k]] for k,b in enumerate(self.blocks)])

def run_one(task,method,seed,build):
    directory=ROOT/'runs'/task.name/method/('seed_%03d'%seed)
    directory.mkdir(parents=True,exist_ok=True)
    result=directory/'result.json'
    with (directory/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if result.exists():return
        random.seed(seed);np.random.seed(seed)
        if 'torch' in sys.modules:sys.modules['torch'].manual_seed(seed)
        ids=task.meta['starts'][seed-1][:]
        policy=None
        ledger=directory/'trajectory.json'
        archived=json.loads(ledger.read_text()) if ledger.exists() else ids
        while True:
            if len(ids)<=len(archived) and archived[:len(ids)]!=ids:
                raise RuntimeError('Replay disagrees with previously committed batch')
            if len(ids)>=len(archived):dump(ledger,ids)
            scores=task.score[ids]
            hits=np.flatnonzero(task.eligible[ids])
            if len(hits) or len(ids)==100:break
            if policy is None:policy=build(task,method,seed,directory)
            chosen=list(map(int,policy(ids)))
            if len(chosen)!=task.batch_size or min(chosen)<0 or max(chosen)>=task.n or len(set(ids+chosen))!=len(ids)+task.batch_size:
                raise ValueError(('Invalid proposed batch',chosen))
            ids+=chosen
        dump(result,dict(dataset=task.name,method=method,seed=seed,experiments=len(ids),success=bool(len(hits)),
                         first_hit_position=int(hits[0])+1 if len(hits) else None,best=float(scores.max())))
        error=directory/'last_error.txt'
        if error.exists():error.unlink()
        print(task.name,method,seed,len(ids),bool(len(hits)),flush=True)

def loop(build):
    import multiprocessing as mp
    method,name=sys.argv[1:3]
    seeds=list(range(int(os.environ.get('FIRST','1')),int(os.environ.get('LAST','100'))+1))
    seeds=seeds[int(os.environ.get('SHARD','0'))::int(os.environ.get('SHARDS','1'))]
    global STATE
    STATE=(Task(name),method,build)
    workers=int(os.environ.get('WORKERS','1'))
    if workers==1:
        results=[work(s) for s in seeds]
    else:
        with mp.get_context('fork').Pool(workers) as pool:results=pool.map(work,seeds,chunksize=1)
    if not all(results):raise RuntimeError('Failed seeds: '+str([s for s,v in zip(seeds,results) if not v]))

def work(seed):
    task,method,build=STATE
    try:run_one(task,method,seed,build);return True
    except Exception:
        folder=ROOT/'runs'/task.name/method/('seed_%03d'%seed)
        (folder/'last_error.txt').write_text(traceback.format_exc())
        traceback.print_exc();return False

if __name__=='__main__':prepare()
