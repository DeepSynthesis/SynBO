"""Cache native Gryffin densities with contiguous storage for categorical libraries."""
import ctypes
import numpy as np


def install(library):
    from gryffin.bayesian_network import bayesian_network
    native = bayesian_network.KernelEvaluator
    routine = ctypes.CDLL(library).categorical_density
    pointer = ctypes.c_void_p
    routine.argtypes = [pointer] * 4 + [ctypes.c_size_t] * 2 + [pointer] + [ctypes.c_double] * 2 + [pointer] * 2
    routine.restype = None

    class CategoricalEvaluator:
        def __init__(self, **params):
            self.native = native(**params)
            probs = params['cat_probs']
            self.draws, self.observations, count = probs.shape
            offsets = []
            start = 0
            while start < count:
                offsets.append(start)
                start += int(params['kernel_sizes'][start])
            assert len(offsets) in (3, 4, 5) and self.draws > 101
            self.offsets = offsets
            self.probs = probs
            self.ptrs = None
            self.pair_products = {}
            self.objectives = np.ascontiguousarray(params['objs'], dtype=np.float64)
            self.lower_bound = float(params['lower_prob_bound'])
            self.inverse_volume = float(params['inv_vol'])
            self.scratch = np.empty(self.observations)
            self.output = np.empty(2)
            self.checked = 0

        def __getattr__(self, name):
            return getattr(self.native, name)

        def get_kernel_contrib(self, sample):
            if self.ptrs is None:
                self.contiguous = np.ascontiguousarray(self.probs.transpose(2, 0, 1), dtype=np.float64)
                self.ptrs = [part.ctypes.data for part in self.contiguous]
            legs = [self.ptrs[o + int(x)] for o, x in zip(self.offsets, sample)]
            if len(legs) == 5:
                pair = (int(sample[0]), self.offsets[1] + int(sample[1]))
                if pair not in self.pair_products:
                    self.pair_products[pair] = self.contiguous[pair[0]] * self.contiguous[pair[1]]
                legs = [self.pair_products[pair].ctypes.data] + legs[2:]
            if len(legs) == 3:
                legs.append(None)
            routine(*legs, self.draws, self.observations, self.objectives.ctypes.data,
                    self.lower_bound, self.inverse_volume, self.scratch.ctypes.data, self.output.ctypes.data)
            if self.checked < 8:
                num, inv_den, probs = self.native.get_kernel_contrib(sample)
                np.testing.assert_array_equal(self.scratch, np.asarray(probs))
                np.testing.assert_array_equal(self.output, [num, inv_den])
                self.checked += 1
            return self.output[0], self.output[1], self.scratch

    def evaluator(**params):
        if np.all(params['kernel_types'] == 2) and params['cat_probs'].shape[0] > 101:
            return CategoricalEvaluator(**params)
        return native(**params)

    bayesian_network.KernelEvaluator = evaluator
