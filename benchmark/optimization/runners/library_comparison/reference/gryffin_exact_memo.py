"""Exact, model-epoch-scoped memoization of native categorical kernel values.

The native package already has a categorical cache, but this installed version
does not invalidate it after rebuilding its kernels. We therefore leave its
configuration unchanged and cache only identical float64 categorical vectors
within one build_kernels epoch. Every cache miss calls the original native
function; continuous/mixed spaces bypass the cache entirely. No RNG is used.
"""
from functools import wraps
import numpy as np


def install():
    from gryffin.bayesian_network.bayesian_network import BayesianNetwork
    if getattr(BayesianNetwork, '_synbo_exact_memo_installed', False):
        return
    original_build = BayesianNetwork.build_kernels
    original_value = BayesianNetwork.kernel_contribution

    @wraps(original_build)
    def build(self, *args, **kwargs):
        result = original_build(self, *args, **kwargs)
        self._synbo_exact_kernel_cache = {}
        self._synbo_exact_cache_hits = 0
        self._synbo_exact_cache_misses = 0
        return result

    @wraps(original_value)
    def value(self, proposed_sample):
        if not np.all(self.kernel_types > 1.5):
            return original_value(self, proposed_sample)
        if not isinstance(proposed_sample, np.ndarray) or proposed_sample.ndim != 1:
            return original_value(self, proposed_sample)
        x = proposed_sample.astype(np.float64)
        if not np.isfinite(x).all() or not np.equal(x, np.floor(x)).all():
            return original_value(self, proposed_sample)
        cache = getattr(self, '_synbo_exact_kernel_cache', None)
        if cache is None:
            cache = self._synbo_exact_kernel_cache = {}
            self._synbo_exact_cache_hits = self._synbo_exact_cache_misses = 0
        key = x.tobytes()
        if key in cache:
            self._synbo_exact_cache_hits += 1
            return cache[key]
        result = original_value(self, proposed_sample)
        cache[key] = result
        self._synbo_exact_cache_misses += 1
        return result

    BayesianNetwork.build_kernels = build
    BayesianNetwork.kernel_contribution = value
    BayesianNetwork._synbo_exact_memo_installed = True


def statistics(optimizer):
    network = optimizer.bayesian_network
    return {'hits': int(getattr(network, '_synbo_exact_cache_hits', 0)),
            'misses': int(getattr(network, '_synbo_exact_cache_misses', 0)),
            'entries': len(getattr(network, '_synbo_exact_kernel_cache', {})),
            'categorical_only': bool(np.all(network.kernel_types > 1.5))}
