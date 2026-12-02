"""Lookup table operator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import torch
from typing_extensions import TypeVarTuple, Unpack

from mr2.operators.Operator import Operator
from mr2.utils.interpolate import _interp_along_axis, _interpolation_bracket, _lerp_samples
from mr2.utils.reshape import normalize_index, unsqueeze_right
from mr2.utils.TensorList import TensorList

Tin = TypeVarTuple('Tin')


class LookupTableOp(Operator[Unpack[Tin], tuple[torch.Tensor,]]):
    r"""Interpolated lookup-table operator.

    This operator approximates a tensor-valued generating function on a regular
    rectangular grid and evaluates it by multilinear interpolation. It is
    intended as a surrogate for expensive signal models such as sequence-
    specific MRF simulations.

    If ``index_of_scaling_parameter`` is provided, that parameter is excluded
    from the lookup grid. The lookup table is then built for unit scale, and the
    interpolated result is multiplied by the scaling parameter in the forward
    pass.
    """

    def __init__(
        self,
        generating_function: Callable[[Unpack[Tin]], tuple[torch.Tensor,]],
        parameter_ranges: Sequence[tuple[float, float, int]],
        index_of_scaling_parameter: int | None = None,
    ) -> None:
        """Initialize the lookup-table operator.

        Parameters
        ----------
        generating_function
            Function mapping parameters to exactly one output tensor.
        parameter_ranges
            Regular rectangular grid specification for the non-scaling
            parameters. Each entry is ``(minimum, maximum, n_steps)`` and is
            interpreted via ``torch.linspace(minimum, maximum, n_steps)``.
            If ``index_of_scaling_parameter`` is not ``None``, the scaling
            parameter must be omitted from this list.
        index_of_scaling_parameter
            Optional index of a multiplicative scaling parameter. If provided,
            the lookup table is built for unit scale and the forward pass
            multiplies the interpolated result by the supplied scaling tensor.
        """
        super().__init__()
        if not parameter_ranges:
            raise ValueError('parameter_ranges must not be empty.')
        if any(n_steps < 2 for _, _, n_steps in parameter_ranges):
            raise ValueError('Each parameter range must contain at least two grid points.')

        self._n_lookup_parameters = len(parameter_ranges)
        self._scaling_position = (
            None
            if index_of_scaling_parameter is None
            else normalize_index(self._n_lookup_parameters + 1, index_of_scaling_parameter)
        )

        grid_axes = [
            torch.linspace(minimum, maximum, n_steps, dtype=torch.float32)
            for minimum, maximum, n_steps in parameter_ranges
        ]
        grid_sizes = tuple(len(axis) for axis in grid_axes)
        self._grid_axes = TensorList(grid_axes)

        mesh = torch.meshgrid(*grid_axes, indexing='ij')
        if self._scaling_position is None:
            function_args = mesh
        else:
            function_args = (
                *mesh[: self._scaling_position],
                torch.tensor(1.0),
                *mesh[self._scaling_position :],
            )

        (lut,) = generating_function(*cast(tuple[Unpack[Tin]], function_args))
        if lut.shape[-self._n_lookup_parameters :] != grid_sizes:
            raise ValueError(
                'LookupTableOp expects the generating_function output to broadcast over the lookup grid as trailing '
                f'dimensions {grid_sizes}, got shape {tuple(lut.shape)}.'
            )

        self._value_shape = lut.shape[: -self._n_lookup_parameters]
        self._value_ndim = len(self._value_shape)
        lut = lut.permute(
            *range(lut.ndim - self._n_lookup_parameters, lut.ndim),
            *range(lut.ndim - self._n_lookup_parameters),
        ).contiguous()
        self._lut = lut

    def __call__(self, *parameters: Unpack[Tin]) -> tuple[torch.Tensor,]:
        """Evaluate the interpolated lookup table.

        Parameters
        ----------
        *parameters
            Parameter tensors for the generating function. The tensors are
            broadcast to a common batch shape before interpolation. If a
            scaling parameter was configured at initialization, it is excluded
            from the lookup grid and applied multiplicatively to the
            interpolated unit-scale output.

        Returns
        -------
            interpolated output tensor.
        """
        return super().__call__(*parameters)

    def forward(self, *parameters: Unpack[Tin]) -> tuple[torch.Tensor,]:
        """Apply forward of LookupTableOp.

        .. note::
            Prefer calling the instance of the LookupTableOp as ``operator(x)``
            over directly calling this method.
        """
        n_total_parameters = self._n_lookup_parameters + (self._scaling_position is not None)
        if len(parameters) != n_total_parameters:
            raise ValueError(f'LookupTableOp expects {n_total_parameters} input parameters, got {len(parameters)}.')
        if not all(isinstance(p, torch.Tensor) for p in parameters):
            raise ValueError('All input parameters must be tensors.')

        parameters_broadcast = torch.broadcast_tensors(*parameters)
        batch_shape = parameters_broadcast[0].shape

        if self._scaling_position is None:
            lookup_parameters = parameters_broadcast
            scale = None
        else:
            scale = parameters_broadcast[self._scaling_position]
            lookup_parameters = tuple(p for i, p in enumerate(parameters_broadcast) if i != self._scaling_position)

        flattened_parameters = tuple(p.flatten() for p in lookup_parameters)
        scale_flat = None if scale is None else scale.flatten()
        if self._n_lookup_parameters == 1:
            (query,) = flattened_parameters
            result_flat = _interp_along_axis(query, self._grid_axes[0], self._lut)
        else:
            result_flat = self._interpolate_corners(flattened_parameters)

        if scale_flat is not None:
            result_flat = unsqueeze_right(scale_flat, self._value_ndim) * result_flat

        result = result_flat.reshape(*batch_shape, *self._value_shape)
        if self._value_ndim:
            result = torch.moveaxis(
                result,
                tuple(range(-self._value_ndim, 0)),
                tuple(range(self._value_ndim)),
            ).contiguous()
        return (result,)

    def _interpolate_corners(self, queries: tuple[torch.Tensor, ...]) -> torch.Tensor:
        (x1, weight_x), (y1, weight_y), *remaining = [
            _interpolation_bracket(query, axis, self._lut.dtype)
            for query, axis in zip(queries, self._grid_axes, strict=True)
        ]
        # Broadcast the indices across the corners of the remaining axes.
        x1 = unsqueeze_right(x1, len(remaining))
        y1 = unsqueeze_right(y1, len(remaining))
        x0, y0 = x1 - 1, y1 - 1
        indices = []
        for dim, (upper, _) in enumerate(remaining):
            index_shape = [upper.numel(), *([1] * len(remaining))]
            index_shape[dim + 1] = 2
            indices.append(torch.stack((upper - 1, upper), dim=1).reshape(index_shape))

        # Interpolate the first pair as the corners are gathered to limit peak memory.
        weight_x = unsqueeze_right(weight_x, len(remaining) + self._value_ndim)
        weight_y = unsqueeze_right(weight_y, len(remaining) + self._value_ndim)
        lower = _lerp_samples(self._lut[(x0, y0, *indices)], self._lut[(x1, y0, *indices)], weight_x)
        upper = _lerp_samples(self._lut[(x0, y1, *indices)], self._lut[(x1, y1, *indices)], weight_x)
        corners = _lerp_samples(lower, upper, weight_y)

        # Reduce each pair in grid order to match the iterative interpolation.
        for dim in range(0, len(remaining) - 1, 2):
            lower_x, upper_x = corners.unbind(dim=1)
            weight_x = unsqueeze_right(remaining[dim][1], lower_x.ndim - 1)
            lower_y, upper_y = _lerp_samples(lower_x, upper_x, weight_x).unbind(dim=1)
            weight_y = unsqueeze_right(remaining[dim + 1][1], lower_y.ndim - 1)
            corners = _lerp_samples(lower_y, upper_y, weight_y)

        if len(remaining) % 2:
            lower, upper = corners.unbind(dim=1)
            corners = _lerp_samples(lower, upper, unsqueeze_right(remaining[-1][1], self._value_ndim))
        return corners
