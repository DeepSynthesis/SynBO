"""Scoped, mathematically equivalent overflow repair for native Gryffin softmax.

No environment files are modified. No sampling, model, loss, training schedule,
temperature, acquisition policy or RNG draws are changed.
"""
import hashlib
import inspect
from pathlib import Path
import textwrap


def install():
    import gryffin.bayesian_network.torch_interface.numpy_graph as module
    raw = inspect.getsource(module.NumpyGraph.compute_kernels)
    # The native method has a commented-out line at column zero, so generic
    # dedent cannot remove the class's four-space method indentation.
    original = ''.join(line[4:] if line.startswith('    ') else line for line in raw.splitlines(True))
    patterns = [
        'exp_samples = np.exp((post_support + gumbel_samples) / post_temperature)',
        'exp_samples = np.exp((post_support + gumbel_samples) / post_temperature )',
    ]
    replacement = ('logits = (post_support + gumbel_samples) / post_temperature\n'
                   '            exp_samples = np.exp(logits - np.max(logits, axis=2, keepdims=True))')
    fixed = original
    for pattern in patterns:
        assert fixed.count(pattern) == 1, 'Unexpected native Gryffin source; refuse unverified patch'
        fixed = fixed.replace(pattern, replacement)
    namespace = dict(module.__dict__)
    exec(compile(fixed, str(Path(__file__).resolve()) + ':native_stable_softmax', 'exec'), namespace)
    module.NumpyGraph.compute_kernels = namespace['compute_kernels']
    return {'repair': 'Subtract categorical/discrete logit maximum before exp; algebraically identical normalized exponential',
            'original_method_sha256': hashlib.sha256(original.encode()).hexdigest(),
            'fixed_method_sha256': hashlib.sha256(fixed.encode()).hexdigest(),
            'scope': 'This process only; native environment files unchanged', 'original': original, 'fixed': fixed}


if __name__ == '__main__':
    import difflib
    import json
    import numpy as np
    info = install()
    root = Path(__file__).resolve().parent / 'numerical_diagnostics'
    root.mkdir(exist_ok=True)
    (root / 'gryffin_compute_kernels_original.py.txt').write_text(info.pop('original'))
    fixed = info.pop('fixed')
    original = (root / 'gryffin_compute_kernels_original.py.txt').read_text()
    (root / 'gryffin_compute_kernels_fixed.py.txt').write_text(fixed)
    (root / 'gryffin_softmax_numerical_fix.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True), fixed.splitlines(True), fromfile='native_original', tofile='scoped_numerical_fix')))
    rng = np.random.RandomState(123)
    logits = rng.normal(size=(100, 10, 22)) * 10
    old = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    shifted = np.exp(logits - logits.max(axis=2, keepdims=True))
    new = shifted / shifted.sum(axis=2, keepdims=True)
    info['finite_domain_max_abs_error'] = float(np.max(np.abs(old - new)))
    assert np.allclose(old, new, rtol=1e-14, atol=1e-14)
    extreme = np.array([[[1000., 999., -1000.]]])
    shifted = np.exp(extreme - extreme.max(axis=2, keepdims=True))
    normalized = shifted / shifted.sum(axis=2, keepdims=True)
    assert np.isfinite(normalized).all() and np.allclose(normalized.sum(axis=2), 1.)
    info['extreme_logits_finite_normalized'] = True
    (root / 'gryffin_softmax_validation.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
