"""Gridding-based Pipe density compensation."""

from collections.abc import Sequence
from itertools import product
from math import ceil, isfinite
from typing import TypeAlias, cast

import torch
from pytorch_finufft.functional import finufft_type1, finufft_type2

from mr2.utils.reshape import unsqueeze_at

GridShape: TypeAlias = tuple[int] | tuple[int, int] | tuple[int, int, int]


@torch.no_grad()
def dcf_pipe(
    traj: torch.Tensor,
    encoding_matrix: Sequence[int],
    n_iterations: int = 10,
    oversampling: float = 2.0,
) -> torch.Tensor:
    r"""Calculate positive real Pipe density compensation.

    Iterate :math:`w \leftarrow w / |G^H G w|`, starting from ones, where
    :math:`G` spreads samples onto a periodic Cartesian grid. Only spreading
    and interpolation are used, without FFTs or deconvolution.

    Parameters
    ----------
    traj
        Coordinates in encoded-grid units, shaped `(..., directions, k2, k1, k0)`.
        Leading dimensions describe independent trajectories. One to three
        coordinate directions are supported. Unbatched inputs can omit leading
        singleton sample axes, for example `(directions, k1, k0)`.
    encoding_matrix
        Encoded matrix sizes in the same order as the coordinate directions.
        Coordinates have period equal to these sizes.
    n_iterations
        Number of reciprocal iterations, at least one.
    oversampling
        Grid size relative to the encoding matrix, at least one. Each grid axis
        has `max(32, ceil(oversampling * size))` points. The minimum accommodates
        the kernel support. FINUFFT does not oversample a spread-only grid.

    Returns
    -------
        Real weights shaped `(..., k2, k1, k0)`, on the input device and with its
        dtype. Omitted singleton sample axes stay omitted. The samples of a fully
        sampled Cartesian grid have a weight of one.

    Notes
    -----
    Trajectory gradients are not supported by the FINUFFT spread-only backend.

    References
    ----------
    .. [1] Pipe and Menon, Sampling density compensation in MRI: Rationale and an
       iterative numerical solution. Magn. Reson. Med. 41 (1999), 179-186.
    """
    sizes = tuple(encoding_matrix)
    direction_dim = -4 if traj.ndim >= 4 else 0
    if not 1 <= len(sizes) <= 3 or traj.ndim < 2 or traj.shape[direction_dim] != len(sizes):
        raise ValueError('Expected one to three coordinate directions matching encoding_matrix.')
    if any(size < 1 for size in sizes):
        raise ValueError('encoding_matrix sizes must be positive.')
    if n_iterations < 1 or not isfinite(oversampling) or oversampling < 1:
        raise ValueError('n_iterations must be positive and oversampling must be finite and at least one.')
    if traj.dtype not in (torch.float32, torch.float64) or not traj.isfinite().all() or traj.numel() == 0:
        raise ValueError('traj must contain finite float32 or float64 coordinates.')

    grid_shape = cast(GridShape, tuple(max(32, ceil(oversampling * size)) for size in sizes))
    output_shape = (*traj.shape[:-4], *traj.shape[-3:]) if traj.ndim >= 4 else traj.shape[1:]
    traj = unsqueeze_at(traj, dim=1, n=max(0, 4 - traj.ndim))
    batch_shape = traj.shape[:-4]
    sample_shape = traj.shape[-3:]
    options = {'eps': 1e-6, 'upsampfac': 2.0, 'modeord': 0}
    options['gpu_spreadinterponly' if traj.is_cuda else 'spreadinterponly'] = 1
    if not traj.is_cuda:
        # FINUFFT rejects tolerances below its error estimate; here eps only selects the kernel.
        options.update(allow_tol_too_small=1, showwarn=0)
    scale = traj.new_tensor([2 * torch.pi / size for size in sizes])[:, None]
    complex_dtype = torch.complex128 if traj.dtype == torch.float64 else torch.complex64

    def overlap(points: torch.Tensor, weight: torch.Tensor, grid_shape: GridShape) -> torch.Tensor:
        """Sum the weights of all samples close to each sample."""
        grid = finufft_type1(points, weight.to(complex_dtype), grid_shape, isign=1, **options)
        return finufft_type2(points, grid, isign=-1, **options).abs()

    # The samples of a fully sampled Cartesian grid should have a weight of one. The kernel is separable.
    normalization = 1.0
    for size, n_grid in zip(sizes, grid_shape, strict=True):
        cartesian = 2 * torch.pi * torch.arange(size).to(traj)[None] / size - torch.pi
        normalization *= overlap(cartesian, torch.ones_like(cartesian[0]), (n_grid,)).mean().item()

    results = []
    for index in product(*(range(size) for size in batch_shape)):
        # FINUFFT takes one point list per geometry, with all sample axes combined.
        points = traj[index].flatten(1) * scale
        points = ((points + torch.pi).remainder(2 * torch.pi) - torch.pi).contiguous()
        weight = torch.ones_like(points[0])
        for _ in range(n_iterations):
            weight = weight / overlap(points, weight, grid_shape).clamp_min(torch.finfo(weight.dtype).tiny)
        weight = weight * normalization
        if not (weight.isfinite() & (weight > 0)).all():
            raise RuntimeError('Pipe density compensation did not produce finite positive weights.')
        results.append(weight.reshape(sample_shape))
    return torch.stack(results).reshape(output_shape)
