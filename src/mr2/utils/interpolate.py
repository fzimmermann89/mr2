"""Interpolation of data tensor."""

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torchnd import linear_interpolation_nd, nearest_interpolation_nd

from mr2.utils.reshape import normalize_index, normalize_indices, unsqueeze_right


def _interpolation_bracket(x: torch.Tensor, xp: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    x_clamped = torch.clamp(x, min=xp[0], max=xp[-1])
    upper = torch.searchsorted(xp, x_clamped).clamp(1, len(xp) - 1)
    x0 = xp[upper - 1]
    x1 = xp[upper]
    return upper, ((x_clamped - x0) / (x1 - x0)).to(dtype.to_real())


def _lerp_samples(y0: torch.Tensor, y1: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if y0.is_complex():
        # torch.lerp does not support vectorized complex interpolation with real-valued weights.
        return y0 + weight * (y1 - y0)
    return torch.lerp(y0, y1, weight)


def _interp_along_axis(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor, axis: int = 0) -> torch.Tensor:
    """One-dimensional linear interpolation of tensor-valued samples along a chosen axis.

    Evaluates the function at the query coordinates ``x`` based on known sample
    points ``xp`` and tensor-valued samples ``fp``. Interpolation is carried out
    along ``axis`` of ``fp``. Out-of-bounds values are clamped to the boundary
    samples, matching the default behavior of ``numpy.interp``.

    Parameters
    ----------
    x
        Query coordinates at which to evaluate the interpolated values.
    xp
        One-dimensional tensor of strictly increasing sample locations.
        This private helper assumes that ``xp`` is already sorted and contains
        no repeated entries.
    fp
        Tensor of sampled function values. The length of ``fp`` along ``axis``
        must match ``len(xp)``. Any remaining dimensions are treated as value
        dimensions and are preserved in the output.
    axis
        Axis of ``fp`` corresponding to the sample locations ``xp``.

    Returns
    -------
        Interpolated values with shape
        ``(*broadcast(x.shape, fp.shape[:axis]), *fp.shape[axis+1:])``.
    """
    if xp.ndim != 1:
        raise ValueError(f'xp must be one-dimensional, got shape {tuple(xp.shape)}.')
    if fp.ndim == 0:
        raise ValueError('fp must have at least one dimension.')

    axis = normalize_index(fp.ndim, axis)
    n_samples = fp.shape[axis]
    if n_samples != len(xp):
        raise ValueError(f'Length mismatch: xp has length {len(xp)}, but fp.shape[{axis}] = {n_samples}.')

    if n_samples == 1:
        shape = torch.broadcast_shapes(x.shape, fp.shape[:axis])
        return fp.squeeze(axis).expand((*shape, *fp.shape[axis + 1 :]))

    idx, weight = _interpolation_bracket(x, xp, fp.dtype)

    context_shape = torch.broadcast_shapes(x.shape, fp.shape[:axis])
    trailing_shape = fp.shape[axis + 1 :]
    fp = fp.broadcast_to(*context_shape, n_samples, *trailing_shape)
    sample_dim = len(context_shape)

    idx = idx.broadcast_to(context_shape)
    gather_idx = unsqueeze_right(idx, 1 + len(trailing_shape)).expand(*context_shape, 1, *trailing_shape)
    y0 = torch.take_along_dim(fp, gather_idx - 1, dim=sample_dim).squeeze(sample_dim)
    y1 = torch.take_along_dim(fp, gather_idx, dim=sample_dim).squeeze(sample_dim)
    weight = unsqueeze_right(weight.broadcast_to(context_shape), len(trailing_shape))
    return _lerp_samples(y0, y1, weight)


def _interp_rectilinear(
    queries: Sequence[torch.Tensor], axes: Sequence[torch.Tensor], values: torch.Tensor
) -> torch.Tensor:
    """Interpolate tensor-valued samples at paired coordinates on a rectilinear grid.

    Each axis must be strictly increasing and have at least two knots. Each
    query tensor is a vector of the same length, one coordinate per point.
    The sample tensor has leading grid dimensions in axis order. The result
    has a leading query dimension followed by the trailing sample dimensions.
    Queries outside an axis are clamped to its endpoints.
    """
    if len(axes) == 1:
        (query,) = queries
        return _interp_along_axis(query, axes[0], values)

    value_ndim = values.ndim - len(axes)
    (x_upper_idx, weight_x), (y_upper_idx, weight_y), *remaining = [
        _interpolation_bracket(query, axis, values.dtype) for query, axis in zip(queries, axes, strict=True)
    ]
    # Broadcast the indices across the corners of the remaining axes.
    x_upper_idx = unsqueeze_right(x_upper_idx, len(remaining))
    y_upper_idx = unsqueeze_right(y_upper_idx, len(remaining))
    x_lower_idx, y_lower_idx = x_upper_idx - 1, y_upper_idx - 1
    indices = []
    for dim, (upper_idx, _) in enumerate(remaining):
        index_shape = [upper_idx.numel(), *([1] * len(remaining))]
        index_shape[dim + 1] = 2
        indices.append(torch.stack((upper_idx - 1, upper_idx), dim=1).reshape(index_shape))

    # Gather one slice per corner of the first pair, then reduce that pair in grid order.
    weight_x = unsqueeze_right(weight_x, len(remaining) + value_ndim)
    weight_y = unsqueeze_right(weight_y, len(remaining) + value_ndim)
    lower = _lerp_samples(
        values[(x_lower_idx, y_lower_idx, *indices)], values[(x_upper_idx, y_lower_idx, *indices)], weight_x
    )
    upper = _lerp_samples(
        values[(x_lower_idx, y_upper_idx, *indices)], values[(x_upper_idx, y_upper_idx, *indices)], weight_x
    )
    corners = _lerp_samples(lower, upper, weight_y)

    # Reduce each pair in grid order to match the iterative interpolation.
    for dim in range(0, len(remaining) - 1, 2):
        lower, upper = corners.unbind(dim=1)
        first_weight = unsqueeze_right(remaining[dim][1], lower.ndim - 1)
        lower, upper = _lerp_samples(lower, upper, first_weight).unbind(dim=1)
        second_weight = unsqueeze_right(remaining[dim + 1][1], lower.ndim - 1)
        corners = _lerp_samples(lower, upper, second_weight)

    if len(remaining) % 2:
        lower, upper = corners.unbind(dim=1)
        corners = _lerp_samples(lower, upper, unsqueeze_right(remaining[-1][1], value_ndim))
    return corners


def interp(
    x: torch.Tensor,
    xp: torch.Tensor,
    fp: torch.Tensor,
    *,
    left: torch.Tensor | float | None = None,
    right: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """One-dimensional linear interpolation for monotonically increasing sample points.

    Implements numpy.interp

    Evaluates the function at the given coordinates x based on the known points (xp, fp).
    Out-of-bounds values default to fp[0] and fp[-1], matching the default behavior
    of numpy.interp. Custom left/right fill values can be provided.

    Parameters
    ----------
    x
        The x-coordinates at which to evaluate the interpolated values.
    xp
        1d tensor of x coordinates of data points.
        The tensor will be sorted internally if needed.
    fp
        1d tensor of y coordinates matching the length of xp.
    left
        Fill value for x < xp[0]. If None, uses fp[0].
    right
        Fill value for x > xp[-1]. If None, uses fp[-1].

    Returns
    -------
        The interpolated values matching the shape of x.
    """
    if xp.ndim != 1:
        raise ValueError(f'xp must be one-dimensional, got shape {tuple(xp.shape)}.')
    if fp.ndim != 1:
        raise ValueError(f'fp must be one-dimensional for interp, got shape {tuple(fp.shape)}.')
    if len(xp) != len(fp):
        raise ValueError(f'xp and fp must have the same length, got {len(xp)} and {len(fp)}.')

    if not torch.all(xp[:-1] < xp[1:]):
        sorter = torch.argsort(xp)
        xp = xp[sorter]
        fp = fp[sorter]
        if not torch.all(xp[:-1] < xp[1:]):
            raise ValueError('xp must not contain repeated entries.')

    y = _interp_along_axis(x, xp, fp, axis=0)

    if left is not None:
        y = torch.where(x < xp[0], torch.as_tensor(left, dtype=y.dtype, device=y.device), y)
    if right is not None:
        y = torch.where(x > xp[-1], torch.as_tensor(right, dtype=y.dtype, device=y.device), y)

    return y


def interpolate(
    x: torch.Tensor,
    size: Sequence[int],
    dim: Sequence[int],
    mode: Literal['nearest', 'linear', 'area', 'cubic'] = 'linear',
    *,
    align_corners: bool | None = None,
) -> torch.Tensor:
    """Interpolate the tensor x along the axes dim to the new size.

    Parameters
    ----------
    x
        Tensor to interpolate
    size
        New size of the tensor
    dim
        Axes to interpolate over. Must have the same length as size.
    mode
        Interpolation mode.
    align_corners
        Forwarded to interpolation backends for linear and cubic modes.

    Returns
    -------
        The interpolated tensor, with the new size.

    """
    if len(dim) != len(size):
        raise ValueError('Must provide matching length size and dim arguments.')

    dim = normalize_indices(x.ndim, dim)

    # return input tensor if old and new size match
    if all(x.shape[d] == s for s, d in zip(size, dim, strict=True)):
        return x

    if align_corners is not None and mode not in ('linear', 'cubic'):
        raise ValueError("align_corners is only supported for 'linear' and 'cubic' modes.")

    match mode:
        case 'linear':
            return linear_interpolation_nd(x, size=size, dims=dim, align_corners=align_corners or False)
        case 'nearest':
            return nearest_interpolation_nd(x, size=size, dims=dim)
        case 'area':
            if len(dim) not in (1, 2, 3):
                raise ValueError(f"mode='area' requires 1-3 interpolation dimensions, got {len(dim)}.")
        case 'cubic':
            if len(dim) != 2:
                raise ValueError('Cubic interpolation is only supported for two dimensions.')
        case _:
            raise ValueError("mode must be one of 'nearest', 'linear', 'area', or 'cubic'.")

    # torch.nn.functional.interpolate only available for real tensors.
    x_real = torch.view_as_real(x).permute(-1, *range(x.ndim)) if x.is_complex() else x
    dim = tuple(d + 1 for d in dim) if x.is_complex() else tuple(dim)
    non_spatial_axes = tuple(axis for axis in range(x_real.ndim) if axis not in dim)
    permutation = (*non_spatial_axes, *dim)
    inverse_permutation = [0] * x_real.ndim
    for new_axis, old_axis in enumerate(permutation):
        inverse_permutation[old_axis] = new_axis
    x_real = x_real.permute(permutation)
    other_shape = x_real.shape[: -len(dim)]
    x_real = x_real.reshape(-1, 1, *x_real.shape[-len(dim) :])
    x_real = torch.nn.functional.interpolate(
        x_real,
        size=size,
        mode='bicubic' if mode == 'cubic' else mode,
        align_corners=align_corners,
    )
    x_real = x_real.reshape(*other_shape, *size).permute(inverse_permutation)
    return torch.view_as_complex(x_real.permute(*range(1, x.ndim + 1), 0).contiguous()) if x.is_complex() else x_real


def apply_lowres(function: Callable[[torch.Tensor], torch.Tensor], size: Sequence[int], dim: Sequence[int]) -> Callable:
    """Apply function f on low-res version of tensor x and then return the upsampled f(x).

    Parameters
    ----------
    function
        Function to be applied on low-resolution version of tensor.
    size
        Low-resolution size of tensor.
    dim
        Low-resolution axes. Must have the same length as size.

    Returns
    -------
        Function which downsamples tensor, applies function and upsamples result.
    """

    def apply_to_lowres_data(x: torch.Tensor) -> torch.Tensor:
        """Downsample tensor, apply function and upsample result.

        Parameters
        ----------
        x
            Input tensor.

        Returns
        -------
            Tensor in original size with function applied.
        """
        x_lowres = interpolate(x, size, dim)
        x_lowres = function(x_lowres)
        return interpolate(x_lowres, [x.shape[d] for d in dim], dim)

    return apply_to_lowres_data
