"""Independently validate all campaigns and compare each method with SynBO on paired starts."""
from common import *
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
sys.path.insert(0,str(BASE))
from utils.significance import signed_rank_exact,holm

LABELS={'synbo':'SynBO','std':'SynBO (std)','bodi':'BODi','edbo':'EDBO+','dragonfly':'Dragonfly',
        'gryffin':'Gryffin','greedy':'Greedy','ofat':'OFAT','random':'Random'}
COLORS=['#123e75','#518ab2','#c05124','#b92264','#a87505','#454545','#557135','#946659','#909090']

def validate(name):
    data=pd.read_csv(DATA/name/(name+'.csv'))
    task=Task(name)
    if name=='TrpB':
        score=data.fitness.to_numpy()
    else:
        score=(data.peak_score*(1-data.spectral_overlap)*((data.fluo_rate+.01)/2.01)).to_numpy()
    np.testing.assert_allclose(score,task.score,rtol=1e-13,atol=1e-13)
    threshold=float(np.quantile(score,.995))
    assert threshold==task.meta['threshold']
    assert len(task.meta['starts'])==100
    records=[]
    for seed in range(1,101):
        start=np.random.default_rng(seed).permutation(len(data))[:5].tolist()
        assert start==task.meta['starts'][seed-1]
        for slug,label in LABELS.items():
            folder=ROOT/'runs'/name/slug/('seed_%03d'%seed)
            result=json.loads((folder/'result.json').read_text())
            ids=json.loads((folder/'trajectory.json').read_text())
            assert ids[:5]==start and len(ids)==len(set(ids)) and len(ids)%5==0
            assert min(ids)>=0 and max(ids)<len(data) and 5<=len(ids)<=100
            hits=np.flatnonzero(score[ids]>=threshold)
            first=int(hits[0])+1 if len(hits) else None
            assert len(ids)==(5*((first-1)//5+1) if first else 100)
            assert result['dataset']==name and result['method']==slug and result['seed']==seed
            assert result['first_hit_position']==first and result['success']==bool(first) and result['experiments']==len(ids)
            assert np.isclose(result['best'],score[ids].max())
            records.append(dict(dataset=name,method=label,seed=seed,cost=len(ids),success=bool(first),first_hit=first,
                                best=float(score[ids].max()),source=str(folder.relative_to(ROOT))))
    return records

def main():
    data=pd.DataFrame(validate('TrpB')+validate('dye_lasers'))
    data.first_hit=data.first_hit.astype('Int64')
    assert len(data)==1800
    data.to_csv(ROOT/'campaigns.csv',index=False)
    summary=[];comparisons=[];curves=[]
    boot=np.random.default_rng(20261122).integers(0,100,(50000,100))
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.8),sharey=True,layout='constrained')
    for ax,(name,whole) in zip(axes,data.groupby('dataset',sort=False)):
        ref=whole[whole.method=='SynBO'].sort_values('seed')
        for color,label in zip(COLORS,LABELS.values()):
            s=whole[whole.method==label].sort_values('seed'); cost=s.cost.to_numpy();succ=s.success.to_numpy()
            saved=cost-ref.cost.to_numpy()
            assert len(s)==100 and np.array_equal(s.seed,ref.seed)
            curve=[int(np.sum(succ&(cost<=i))) for i in range(0,101,5)]
            assert np.isclose(100-np.array(curve[:-1]).sum()/100*5,cost.mean())
            summary.append(dict(dataset=name,method=label,rounds=len(s),hit_by_25=curve[5],hit_by_50=curve[10],
                hit_by_75=curve[15],hit_by_100=curve[-1],mean_experiments=cost.mean(),median_experiments=np.median(cost)))
            curves.extend(dict(dataset=name,method=label,experiments=i,hit_fraction=c/100) for i,c in zip(range(0,101,5),curve))
            if label!='SynBO':
                low,high=np.quantile(saved[boot].mean(axis=1),[.025,.975])
                a=int(np.sum(ref.success.to_numpy()&~succ));b=int(np.sum(succ&~ref.success.to_numpy()))
                comparisons.append(dict(dataset=name,comparator=label,reference='SynBO',mean_saved_by_synbo=saved.mean(),
                    paired_bootstrap_low=low,paired_bootstrap_high=high,synbo_faster=int((saved>0).sum()),
                    ties=int((saved==0).sum()),comparator_faster=int((saved<0).sum()),
                    synbo_only_hits=a,comparator_only_hits=b,mcnemar_p=binomtest(a,a+b).pvalue if a+b else 1.,
                    **signed_rank_exact(saved)))
            linestyle={'SynBO (std)':'--','OFAT':'-.','Random':':'}.get(label,'-')
            ax.step(range(0,101,5),np.array(curve)/100,where='post',color=color,label=label,
                    linestyle=linestyle,linewidth=2.1 if label=='SynBO' else 1.5)
        ax.set(title=name,xlim=(0,100),ylim=(0,1.025),xlabel='Experiments (completed batches of 5)')
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Runs reaching the top 0.5%')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,frameon=False)
    fig.savefig(ROOT/'attainment.png',dpi=200);plt.close(fig)
    result=pd.DataFrame(summary)
    result.to_csv(ROOT/'summary.csv',index=False)
    sig=pd.DataFrame(comparisons)
    sig['p_holm_within_dataset']=sig.groupby('dataset')['p_raw'].transform(lambda v:holm(v.to_numpy()))
    sig['p_holm_all_16']=holm(sig.p_raw.to_numpy())
    sig['mcnemar_holm_within_dataset']=sig.groupby('dataset')['mcnemar_p'].transform(lambda v:holm(v.to_numpy()))
    sig['mcnemar_holm_all_16']=holm(sig.mcnemar_p.to_numpy())
    sig.to_csv(ROOT/'paired_significance.csv',index=False)
    pd.DataFrame(curves).to_csv(ROOT/'attainment_curve.csv',index=False)
    print(result.to_string(index=False))
if __name__=='__main__':main()
