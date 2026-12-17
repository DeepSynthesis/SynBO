"""One Gryffin trial, compatible with the existing Python 3.7 environment."""
from __future__ import annotations
import copyreg
from datetime import datetime, timedelta, timezone
import fcntl
from functools import partial
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
import traceback
HERE = Path(__file__).resolve().parent
BENCHMARK_ROOT = HERE.parent
GRYFFIN_DIRECTORY = BENCHMARK_ROOT / 'baselines' / 'gryffin'
sys.path.insert(0, str(GRYFFIN_DIRECTORY))

def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)

def runtime_info():
    import pkg_resources
    import gryffin
    return {'python': sys.version, 'executable': sys.executable, 'packages': {p: pkg_resources.get_distribution(p).version for p in ('gryffin', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'torchbnn', 'deap', 'joblib')}, 'package_directory': str(Path(gryffin.__file__).resolve().parent)}

def prepare(dataset, spec, budget, seed):
    import numpy as np
    import pandas as pd
    from gryffin_core import DatasetConfig, build_category_descriptors, create_gryffin_config
    full = pd.read_csv(BENCHMARK_ROOT.parent / 'datasets' / dataset / (dataset + '.csv'))
    allowed = set(['index'] + spec['factors'] + [spec['target']])
    full = full[[column for column in full.columns if column in allowed]]
    if full['index'].duplicated().any() or full[spec['factors']].duplicated().any():
        raise ValueError('Candidate conditions must be unique')
    if not np.isfinite(full[spec['target']].to_numpy(float)).all():
        raise ValueError('Non-finite outcomes')
    descriptor_dir = BENCHMARK_ROOT.parent / 'datasets' / dataset / 'descriptors'
    tables = {factor: pd.read_csv(descriptor_dir / (factor + '_' + suffix + '.csv'), index_col=0) for factor, suffix in spec['gryffin_descriptors'].items()}
    config = DatasetConfig(dataset=dataset, desc_columns=list(tables), desc_suffix=list(spec['gryffin_descriptors'].values()), objectives=[spec['target']], objective_modes=['max'], budget=budget, batch_size=spec['batch_size'])
    categories = build_category_descriptors(tables, list(tables), n_components=config.n_components, variance_threshold=config.variance_threshold)
    gryffin_config = create_gryffin_config(full, categories, config, random_seed=seed)
    gryffin_config['general']['num_cpus'] = 1
    return (full, gryffin_config)

def actual_params(row, spec):
    categorical = set(spec['gryffin_descriptors'])
    return {factor: str(row[factor]) if factor in categorical else float(row[factor]) for factor in spec['factors']}

class FiniteTableMapper:
    """Map native proposals to distinct real conditions without inspecting yields."""

    def __init__(self, full, spec):
        import numpy as np
        self.spec = spec
        self.ids = full['index'].astype(int).to_numpy()
        self.categorical = list(spec['gryffin_descriptors'])
        self.continuous = [c for c in spec['factors'] if c not in self.categorical]
        self.category_values = {c: full[c].astype(str).to_numpy() for c in self.categorical}
        self.continuous_values = full[self.continuous].to_numpy(float) if self.continuous else np.empty((len(full), 0))
        self.parameters = [actual_params(row, spec) for _, row in full[spec['factors']].iterrows()]

    def choose(self, proposal, unavailable, optimizer, strategy_index):
        import numpy as np
        from gryffin.observation_processor import param_dict_to_vector
        available = ~np.isin(self.ids, list(unavailable))
        mask = available.copy()
        for column in self.categorical:
            mask &= self.category_values[column] == str(proposal[column])
        positions = np.flatnonzero(mask)
        if len(positions):
            if self.continuous:
                proposed = np.asarray([proposal[c] for c in self.continuous], dtype=float)
                distances = np.sum((self.continuous_values[positions] - proposed) ** 2, axis=1)
                position = int(positions[int(np.argmin(distances))])
                mode = 'nearest_unused_same_categories'
            else:
                position = int(positions[0])
                mode = 'exact'
        else:
            positions = np.flatnonzero(available)
            if not len(positions):
                raise ValueError('No unused conditions remain')
            scores = []
            for p in positions:
                vector = param_dict_to_vector(self.parameters[int(p)], param_names=optimizer.config.param_names, param_options=optimizer.config.param_options, param_types=optimizer.config.param_types)
                scores.append(float(optimizer.acquisition.eval_acquisition(vector, strategy_index)))
            if not np.isfinite(scores).all():
                raise ValueError('Non-finite Gryffin acquisition value')
            position = int(positions[int(np.argmin(scores))])
            mode = 'finite_acquisition_alternative'
        return (int(self.ids[position]), self.parameters[position].copy(), mode)

def save_checkpoint(folder, state):
    from joblib.externals import cloudpickle
    from rich.console import Console
    import pandas as pd
    copyreg.pickle(Console, lambda console: (partial(Console, force_terminal=False, color_system=None), ()))
    temporary = folder / 'checkpoint.pkl.tmp'
    with temporary.open('wb') as handle:
        cloudpickle.dump(state, handle, protocol=4)
    temporary.replace(folder / 'checkpoint.pkl')
    temporary = folder / 'history.csv.tmp'
    pd.DataFrame(state['records']).to_csv(temporary, index=False)
    temporary.replace(folder / 'history.csv')

def run_round(output, dataset, round_id, interrupt_after_batches=None):
    import numpy as np
    import pandas as pd
    import torch
    from gryffin import Gryffin
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    if output.parent != (HERE / 'results').resolve() or manifest['method'] != 'Gryffin':
        raise ValueError('Invalid Gryffin output directory')
    folder = output / 'rounds' / dataset / ('round_%03d' % round_id)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.trial.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary_path = folder / 'summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            return summary
        spec = manifest['dataset_specs'][dataset]
        seed, budget, target = (round_id + 1, manifest['budget'], manifest['target'])
        initial_ids = manifest['initial_ids'][dataset][str(round_id)]
        started = time.perf_counter()
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        full, config = prepare(dataset, spec, budget, seed)
        lookup = full.set_index('index')
        mapper = FiniteTableMapper(full, spec)
        if (folder / 'checkpoint.pkl').exists():
            with (folder / 'checkpoint.pkl').open('rb') as handle:
                state = pickle.load(handle)
            optimizer, records, observations = (state['optimizer'], state['records'], state['observations'])
            optimizer.sample_selector.problem_type = sys.intern(optimizer.sample_selector.problem_type)
            previous_seconds = state['elapsed_seconds']
            if [r['sample_index'] for r in records[:len(initial_ids)]] != initial_ids:
                raise ValueError('Checkpoint initial design changed')
            np.random.set_state(state['numpy_random_state'])
            random.setstate(state['python_random_state'])
            torch.set_rng_state(state['torch_random_state'])
            temporary = folder / 'history.csv.tmp'
            pd.DataFrame(records).to_csv(temporary, index=False)
            temporary.replace(folder / 'history.csv')
            print('Resumed', dataset, round_id, 'at', len(records), 'experiments', flush=True)
        else:
            optimizer = Gryffin(config_dict=config)
            records, observations, previous_seconds = ([], [], 0.0)
        atomic_json(folder / 'worker.json', {'pid': os.getpid(), 'dataset': dataset, 'round_id': round_id})
        batches = 0
        while len(records) < budget and (not records or max((r[spec['target']] for r in records)) < target):
            batch = len(records) // spec['batch_size']
            count = min(spec['batch_size'], budget - len(records))
            unavailable = set((r['sample_index'] for r in records))
            selected = []
            if not records:
                for idx in initial_ids:
                    params = actual_params(lookup.loc[idx], spec)
                    selected.append((idx, params, params.copy(), 'initial'))
            else:
                proposals = optimizer.recommend(observations=observations)
                if len(proposals) < count:
                    raise ValueError('Gryffin returned an incomplete batch')
                for j, proposal in enumerate(proposals[:count]):
                    idx, params, mode = mapper.choose(proposal, unavailable, optimizer, j)
                    unavailable.add(idx)
                    selected.append((idx, params, proposal, mode))
            if len(selected) != count or len(set((item[0] for item in selected))) != count:
                raise ValueError('Incomplete or duplicate batch')
            for idx, params, proposal, mode in selected:
                value = float(lookup.loc[idx, spec['target']])
                observation = params.copy()
                observation[spec['target']] = value
                observations.append(observation)
                row = {'batch': batch, 'sample_index': int(idx), 'round_id': round_id, 'seed': seed, 'experiment_number': len(records) + 1, 'gryffin_mapping': mode, 'gryffin_proposal': json.dumps({k: str(v) if k in spec['gryffin_descriptors'] else float(v) for k, v in proposal.items()}, sort_keys=True)}
                row.update(lookup.loc[idx, spec['factors'] + [spec['target']]].to_dict())
                records.append(row)
            elapsed = previous_seconds + time.perf_counter() - started
            save_checkpoint(folder, {'optimizer': optimizer, 'records': records, 'observations': observations, 'elapsed_seconds': elapsed, 'numpy_random_state': np.random.get_state(), 'python_random_state': random.getstate(), 'torch_random_state': torch.get_rng_state()})
            atomic_json(folder / 'progress.json', {'dataset': dataset, 'round_id': round_id, 'experiments': len(records), 'best': max((r[spec['target']] for r in records)), 'target_reached': max((r[spec['target']] for r in records)) >= target, 'elapsed_seconds': elapsed})
            print(dataset, 'round', round_id, 'n', len(records), 'best', max((r[spec['target']] for r in records)), 'seconds', round(elapsed, 1), flush=True)
            batches += 1
            if interrupt_after_batches is not None and batches == interrupt_after_batches:
                raise RuntimeError('intentional interruption after committed Gryffin batch')
        history = pd.DataFrame(records)
        if history['sample_index'].duplicated().any():
            raise ValueError('Repeated actual experiments in history')
        observed = lookup.loc[history['sample_index'], spec['target']].to_numpy(float)
        np.testing.assert_allclose(history[spec['target']].to_numpy(float), observed)
        hits = np.flatnonzero(observed >= target)
        first_hit = int(hits[0]) + 1 if len(hits) else None
        summary = {'dataset': dataset, 'method': 'Gryffin', 'round_id': round_id, 'seed': seed, 'initial_ids': initial_ids, 'batch_size': spec['batch_size'], 'target': target, 'budget': budget, 'experiments': len(records), 'target_reached': first_hit is not None, 'first_hit_experiments': first_hit, 'first_hit_batch_experiments': len(records) if first_hit else None, 'restricted_experiments': first_hit if first_hit is not None else budget, 'finite_acquisition_alternatives': sum((r['gryffin_mapping'] == 'finite_acquisition_alternative' for r in records)), 'best': float(observed.max()), 'elapsed_seconds': previous_seconds + time.perf_counter() - started}
        atomic_json(summary_path, summary)
        try:
            (folder / 'error.json').unlink()
        except FileNotFoundError:
            pass
        return summary
if __name__ == '__main__':
    if sys.argv[1:] == ['--runtime-info']:
        print(json.dumps(runtime_info()))
    else:
        output, dataset, round_id = sys.argv[1:4]
        try:
            run_round(output, dataset, int(round_id))
        except Exception:
            folder = Path(output) / 'rounds' / dataset / ('round_%03d' % int(round_id))
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(folder / 'error.json', {'dataset': dataset, 'round_id': int(round_id), 'traceback': traceback.format_exc()})
            raise
