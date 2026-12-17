"""Validate full-library attainment trajectories and summarize completed campaigns."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from run_full_library_attainment import BUDGET, DATA, DYE, MODEL, OUT, RESULT_NAMES, ROUNDS, SIZE, TARGETS


def read_campaigns(name):
    root = OUT / name
    oracle = pd.read_csv(DATA / name / f'{name}.csv')
    if name == DYE:
        scores = oracle.peak_score * (1 - oracle.spectral_overlap) * (oracle.fluo_rate + .01) / 2.01
    else:
        scores = oracle[TARGETS[name][0]]
    threshold = float(scores.quantile(.995))
    starts = json.loads((DATA / name / 'start_point.json').read_text())
    proto = json.loads((root/'protocol.json').read_text())
    assert threshold == proto['threshold'] and (scores >= threshold).sum() == proto['qualifying']
    records = []
    for r in range(1, ROUNDS + 1):
        folder = root / f'round_{r:02d}'
        result = json.loads((folder/'result.json').read_text())
        trace = pd.read_csv(folder/'trajectory.csv')
        ids = trace.row.to_numpy(dtype=int)
        assert len(trace) == result['experiments'] and SIZE <= len(ids) <= BUDGET and len(ids) % SIZE == 0
        assert ids[:SIZE].tolist() == starts[f'round{r}'] and len(set(ids)) == len(ids)
        assert np.all((ids >= 0) & (ids < len(oracle)))
        scored = scores.iloc[ids].to_numpy()
        np.testing.assert_allclose(trace.attainment_score, scored, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(trace[TARGETS[name]], oracle[TARGETS[name]].iloc[ids], rtol=1e-12, atol=1e-14)
        hits = np.flatnonzero(scored >= threshold)
        first = int(hits[0]) + 1 if hits.size else None
        assert result['first_hit_position'] == first and result['success'] == bool(hits.size)
        assert len(ids) == (((first + SIZE - 1)//SIZE)*SIZE if hits.size else BUDGET)
        if name == 'TrpB':
            result['imputed_experiments'] = int(oracle.iloc[ids].fitness_source.eq('author_knn_imputed').sum())
            result['imputed_first_hit'] = bool(hits.size and oracle.iloc[ids[hits[0]]].fitness_source == 'author_knn_imputed')
        records.append(result)
    return records


def main():
    campaigns = pd.DataFrame([row for name in TARGETS for row in read_campaigns(name)])
    campaigns.to_csv(OUT/'campaigns.csv',index=False)
    summary, curves = [], []
    fig, ax = plt.subplots(figsize=(7.2,4.2), layout='constrained')
    for name, group in campaigns.groupby('dataset', sort=False):
        group = group.sort_values('round')
        costs = group.experiments
        success = group.success
        assert len(group) == ROUNDS
        row = dict(dataset=name, campaigns=len(group), successes=int(success.sum()),
                   censored=int((~success).sum()), restricted_mean_experiments=costs.mean(),
                   median_experiments=costs.median(), q25=costs.quantile(.25), q75=costs.quantile(.75),
                   success_mean_experiments=costs[success].mean(), initial_hits=int((success & (costs == SIZE)).sum()))
        for n in [25,50,100,200]:
            row[f'hit_by_{n}'] = int((success & (costs <= n)).sum())
        summary.append(row)
        counts = [int((success & (costs <= n)).sum()) for n in range(0,BUDGET+1,SIZE)]
        for n,c in zip(range(0,BUDGET+1,SIZE),counts):
            curves.append(dict(dataset=name,experiments=n,hit_campaigns=c,hit_fraction=c/ROUNDS))
        ax.step(range(0,BUDGET+1,SIZE),np.array(counts)/ROUNDS,where='post',label=name)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'attainment_curve.csv',index=False)
    ax.set(xlabel='Experiments (completed batches of 5)',ylabel='Campaigns reaching the top 0.5%',xlim=(0,BUDGET),ylim=(0,1.025))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',alpha=.25)
    ax.legend(loc='lower right')
    fig.savefig(OUT/'attainment_curve.png',dpi=180)
    plt.close(fig)
    if MODEL == 'GP':
        compare_to_combgp(campaigns, pd.DataFrame(curves))
    print(pd.DataFrame(summary).to_string(index=False))


def compare_to_combgp(campaigns, curves):
    baseline = OUT.parent / RESULT_NAMES['CombGP']
    old = pd.read_csv(baseline / 'campaigns.csv')
    keys = ['dataset', 'round', 'seed']
    columns = keys + ['success', 'experiments']
    pairs = campaigns[columns].merge(old[columns], on=keys, how='outer',
                                     suffixes=('_std', '_combgp'), validate='one_to_one', indicator=True)
    assert pairs['_merge'].eq('both').all()
    pairs = pairs.drop(columns='_merge')
    pairs['experiment_difference_std_minus_combgp'] = pairs.experiments_std - pairs.experiments_combgp
    pairs.to_csv(OUT / 'paired_campaigns.csv', index=False)
    old_curves = pd.read_csv(baseline / 'attainment_curve.csv')
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(10.2, 3.4), sharey=True, layout='constrained')
    for name, ax in zip(TARGETS, axes):
        protocol = json.loads((OUT / name / 'protocol.json').read_text())
        original = json.loads((baseline / name / 'protocol.json').read_text())
        assert protocol.pop('model') != original.pop('model') and protocol == original
        for frame, label, color in [(old_curves, 'SynBO', '#28608c'), (curves, 'SynBO (std)', '#a94922')]:
            series = frame.loc[frame.dataset.eq(name)]
            ax.step(series.experiments, series.hit_fraction, where='post', label=label, color=color)
        ax.set(title=name, xlim=(0, BUDGET), ylim=(0, 1.025), xticks=[0, 50, 100, 150, 200])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Campaigns reaching the top 0.5%')
    axes[0].legend(loc='upper left')
    fig.supxlabel('Experiments (completed batches of 5)', fontsize=10)
    fig.savefig(OUT / 'paired_attainment_curve.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
