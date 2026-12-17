"""Hierarchical combination kernel: learned order masses and uniform subsets."""

from itertools import combinations
from math import comb
from numbers import Integral
from typing import Sequence

import numpy as np
import torch
from gpytorch.constraints import Interval
from gpytorch.kernels import Kernel, MaternKernel
from gpytorch.priors import GammaPrior, NormalPrior


class HCKernel(Kernel):
    r"""Block ARD Matérn kernel with coefficients alpha_r / binomial(d, r).

    The standard model includes orders one and two. Higher orders remain
    available when explicitly requested.
    """

    has_lengthscale = False

    def __init__(self, descriptor_dims: Sequence[int], max_order: int = 2, *, _block_scales=None):
        super().__init__()
        self.descriptor_dims = tuple(int(dim) for dim in descriptor_dims)
        if not self.descriptor_dims or any(dim <= 0 for dim in self.descriptor_dims):
            raise ValueError("descriptor_dims must contain positive descriptor block dimensions")
        if isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 1:
            raise ValueError("max_order must be a positive integer")
        self.max_order = min(int(max_order), len(self.descriptor_dims))
        self.num_factors = len(self.descriptor_dims)
        self.num_dims = sum(self.descriptor_dims)
        self.register_buffer("reference", torch.zeros(()))

        self.component_kernels = torch.nn.ModuleList()
        start = 0
        scales = (1.0,) * self.num_factors if _block_scales is None else _block_scales
        for dim, initial_lengthscale in zip(self.descriptor_dims, scales, strict=True):
            component = MaternKernel(
                nu=2.5,
                active_dims=tuple(range(start, start + dim)),
                ard_num_dims=dim,
                lengthscale_prior=GammaPrior(3.0, 3.0 / initial_lengthscale),
            )
            component.lengthscale = initial_lengthscale
            self.component_kernels.append(component)
            start += dim

        if self.max_order > 1:
            self.register_parameter(
                "raw_order_decay", torch.nn.Parameter(torch.zeros(self.max_order - 1))
            )
            self.register_constraint("raw_order_decay", Interval(1e-4, 1.0 - 1e-4))
            initial_decay = torch.full((self.max_order - 1,), float(np.exp(-1.0)))
            initial_raw = self.raw_order_decay_constraint.inverse_transform(initial_decay)
            self.register_prior(
                "order_decay_logit_prior",
                NormalPrior(initial_raw[0].item(), 0.75),
                lambda module: module.raw_order_decay,
                lambda module, value: module.initialize(raw_order_decay=value),
            )
            self.initialize(raw_order_decay=initial_raw)

    @property
    def order_decay(self):
        if self.max_order == 1:
            return self.reference.new_empty(0)
        return self.raw_order_decay_constraint.transform(self.raw_order_decay)

    @property
    def order_masses(self):
        masses = [self.reference.new_tensor(1.0)]
        for decay in self.order_decay:
            masses.append(masses[-1] * decay)
        masses = torch.stack(masses)
        return masses / masses.sum()

    @property
    def term_indices(self):
        # Enumeration is needed only by post-hoc subset analysis.
        return {
            order: tuple(combinations(range(self.num_factors), order))
            for order in range(1, self.max_order + 1)
        }

    def term_weights(self, order):
        if order < 1 or order > self.max_order:
            raise ValueError(f"order must be between 1 and {self.max_order}")
        count = comb(self.num_factors, order)
        return self.reference.new_full((count,), 1.0 / count)

    def covariance_for_orders(self, x1, x2, orders, diag=False, **params):
        if x1.shape[-1] != self.num_dims or x2.shape[-1] != self.num_dims:
            raise ValueError(f"Expected {self.num_dims} descriptor columns")
        selected = tuple(dict.fromkeys(int(order) for order in orders))
        if not selected or any(order < 1 or order > self.max_order for order in selected):
            raise ValueError(f"orders must be between 1 and {self.max_order}")

        # Elementary symmetric polynomials sum subset products in O(d * R).
        elementary = None
        highest_order = max(selected)
        for used, component in enumerate(self.component_kernels, start=1):
            value = component(x1, x2, diag=diag, **params).to_dense()
            if elementary is None:
                elementary = [torch.ones_like(value)] + [
                    torch.zeros_like(value) for _ in range(highest_order)
                ]
            for order in range(min(used, highest_order), 0, -1):
                elementary[order] = elementary[order] + elementary[order - 1] * value
        alpha = self.order_masses
        return sum(
            alpha[order - 1] * elementary[order] / comb(self.num_factors, order)
            for order in selected
        )

    def forward(self, x1, x2, diag=False, **params):
        return self.covariance_for_orders(x1, x2, range(1, self.max_order + 1), diag=diag, **params)
