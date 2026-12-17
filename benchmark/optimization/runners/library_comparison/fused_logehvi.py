"""Finite-library evaluation of BoTorch's fat-tailed, three-objective qLogEHVI.

Only the forward pass is used for discrete acquisition ranking. Reuse each edge
length across all Pareto cells that contain it. Keep odd/even subset reductions
in log space and check against BoTorch for every batch size.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _edge_lengths(improvements, lower_index, log_width, output, edge_count,
                  lower_count, rows, tau: tl.constexpr, Q: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    subsets: tl.constexpr = (1 << Q) - 1
    subset = indices % subsets + 1
    edge = indices // subsets % edge_count
    row = indices // (subsets * edge_count)
    lower = tl.load(lower_index + edge)
    width = tl.load(log_width + edge)
    base = (row * lower_count + lower) * Q
    smallest = tl.full((BLOCK,), float('inf'), tl.float64)
    for i in tl.static_range(Q):
        x = tl.load(improvements + base + i, mask=row < rows, other=0.)
        smallest = tl.minimum(smallest, tl.where((subset & (1 << i)) != 0, x, float('inf')))
    smooth = tl.full((BLOCK,), 0., tl.float64)
    for i in tl.static_range(Q):
        value = tl.load(improvements + base + i, mask=row < rows, other=0.)
        z = (value - smallest) / tau
        smooth += tl.where((subset & (1 << i)) != 0, 2. / (2. + 2. * z + z * z), 0.)
    minimum = smallest - tau * libdevice.log(smooth)
    z = tl.abs(minimum - width) / tau
    length = tl.minimum(minimum, width) - tau * libdevice.log1p(2. / (2. + 2. * z + z * z))
    tl.store(output + indices, length, mask=row < rows)


@triton.jit
def _areas(first, second, third, edge_map, result, n_cells, e0, e1, e2,
           Q: tl.constexpr, CELLS: tl.constexpr):
    row = tl.program_id(1)
    cell = tl.program_id(0) * CELLS + tl.arange(0, CELLS)
    subset = tl.arange(0, 1 << Q) + 1
    count: tl.constexpr = (1 << Q) - 1
    valid = (cell[:, None] < n_cells) & (subset[None, :] <= count)
    volume = tl.full((CELLS, 1 << Q), 0., tl.float64)
    for k in tl.static_range(3):
        index = tl.load(edge_map + k * n_cells + cell, mask=cell < n_cells, other=0)
        if k == 0:
            ptr = first + ((row * e0 + index) * count)[:, None]
        elif k == 1:
            ptr = second + ((row * e1 + index) * count)[:, None]
        else:
            ptr = third + ((row * e2 + index) * count)[:, None]
        volume += tl.load(ptr + subset[None, :] - 1, mask=valid, other=0.)
    cardinality = libdevice.popc(subset)
    odds = tl.full((CELLS,), -float('inf'), tl.float64)
    evens = tl.full((CELLS,), -float('inf'), tl.float64)
    for size in tl.static_range(1, Q + 1):
        terms = tl.where(valid & (cardinality[None, :] == size), volume, -float('inf'))
        peak = tl.max(terms, axis=1)
        safe_peak = tl.where(peak == -float('inf'), 0., peak)
        group = safe_peak + libdevice.log(tl.sum(libdevice.exp(terms - safe_peak[:, None]), axis=1))
        if size <= 2:
            if size == 1:
                odds = group
            else:
                evens = group
        else:
            if size % 2:
                old = odds
            else:
                old = evens
            combined = tl.maximum(old, group) + libdevice.log1p(libdevice.exp(-tl.abs(old - group)))
            combined = tl.where(old == -float('inf'), group, combined)
            if size % 2:
                odds = combined
            else:
                evens = combined
    delta = evens - odds
    correction = tl.where(delta > -0.6931471805599453, libdevice.log(-libdevice.expm1(delta)),
                          libdevice.log1p(-libdevice.exp(delta)))
    area = tl.where(odds == -float('inf'), odds, odds + correction)
    tl.store(result + row * n_cells + cell, area, mask=cell < n_cells)


def evaluate(acq, samples, X=None):
    obj = acq.objective(samples, X=X)
    draws, candidates, q, dimensions = obj.shape
    assert acq.fat and dimensions == 3 and acq.constraints is None and obj.dtype == torch.float64 and 1 <= q <= 5
    if not hasattr(acq, 'fused_edge_maps'):
        edges = []
        cell_maps = []
        for d in range(3):
            bounds = torch.stack((acq.cell_lower_bounds[:, d], acq.cell_upper_bounds[:, d].clamp_max(1e10)), dim=1)
            pairs, mapping = torch.unique(bounds, dim=0, return_inverse=True)
            lower, lower_index = torch.unique(pairs[:, 0].contiguous(), return_inverse=True)
            edges.append((lower, lower_index, (pairs[:, 1] - pairs[:, 0]).log()))
            cell_maps.append(mapping)
        acq.fused_edge_maps = edges, torch.stack(cell_maps).contiguous(), float(acq.tau_max)
    edges, mappings, tau = acq.fused_edge_maps
    rows = draws * candidates
    lengths = []
    for d, (lower, lookup, width) in enumerate(edges):
        imp = acq._log_smooth_relu(obj[..., d].unsqueeze(-2) - lower[:, None]).contiguous()
        out = obj.new_empty(rows, len(width), (1 << q) - 1)
        _edge_lengths[(triton.cdiv(out.numel(), 128),)](imp, lookup, width, out, len(width),
                                                        len(lower), rows, tau, q, 128, enable_fp_fusion=False)
        lengths.append(out)
    cells = mappings.shape[1]
    areas = obj.new_empty(draws, candidates, cells)
    _areas[(triton.cdiv(cells, 8), rows)](*lengths, mappings, areas, cells, *(a.shape[1] for a in lengths),
                                         q, 8, enable_fp_fusion=False)
    return torch.logsumexp(torch.logsumexp(areas, dim=-1), dim=0) - obj.new_tensor(draws).log()
