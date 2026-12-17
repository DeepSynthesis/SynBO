"""Fixed equal-weight descriptor-block kernels from the GP benchmarks."""

import math
from numbers import Integral
from typing import Sequence

import torch
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel


class FixedANOVAKernel(Kernel):
    r"""Sum all component products of orders one through ``max_order``.

    Every subset has coefficient ``outputscale / term_count``. Only the
    global signal amplitude is learned; relative term weights stay equal.
    With unit-diagonal components this gives diagonal ``outputscale`` for
    every order. Orders above the number of blocks are capped at that number.
    """

    has_lengthscale = False

    def __init__(self, components: Sequence[Kernel], max_order: int) -> None:
        super().__init__()
        if not components:
            raise ValueError("Fixed ANOVA requires at least one descriptor block.")
        if isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 1:
            raise ValueError("inter_order (max_order) must be a positive integer.")
        self.components = torch.nn.ModuleList(components)
        self.max_order = min(int(max_order), len(components))
        self.term_count = sum(
            math.comb(len(components), order)
            for order in range(1, self.max_order + 1)
        )
        self.register_parameter("raw_outputscale", torch.nn.Parameter(torch.zeros(())))
        self.register_constraint("raw_outputscale", GreaterThan(1e-8))
        self.initialize(
            raw_outputscale=self.raw_outputscale_constraint.inverse_transform(torch.ones(()))
        )

    @property
    def outputscale(self) -> torch.Tensor:
        return self.raw_outputscale_constraint.transform(self.raw_outputscale)

    @property
    def order_scales(self) -> torch.Tensor:
        """Coefficient per subset, rather than the total weight of an order."""
        return (self.outputscale / self.term_count).expand(self.max_order)

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params
    ) -> torch.Tensor:
        elementary = None
        for used, component in enumerate(self.components, start=1):
            value = component(x1, x2, diag=diag, **params).to_dense()
            if elementary is None:
                elementary = [torch.ones_like(value)] + [
                    torch.zeros_like(value) for _ in range(self.max_order)
                ]
            # Descending updates sum each subset product exactly once without
            # explicitly enumerating the exponentially many subsets.
            for order in range(min(used, self.max_order), 0, -1):
                elementary[order] = elementary[order] + elementary[order - 1] * value
        return self.outputscale * sum(elementary[1:]) / self.term_count
