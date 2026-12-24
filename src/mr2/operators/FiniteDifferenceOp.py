"""Class for Finite Difference Operator."""

from collections.abc import Sequence
from typing import Literal

import torch
from torchnd import pad_nd

from mr2.operators.LinearOperator import LinearOperator
from mr2.utils.typing import HasTensorData


class FiniteDifferenceOp(LinearOperator):
    r"""Finite-difference operator.

    Computes directional discrete derivatives along the axes in ``dim`` (for
    example ``dim=(-2, -1)`` for spatial ``(y, x)`` gradients). One directional
    derivative is computed per axis and stacked along a new leading dimension.

    Each output channel ``i`` computes finite differences along axis
    ``dim[i]``. For ``mode='forward'``, values follow

    .. math::
        y_i[k] = x[k + e_i] - x[k],

    where :math:`e_i` is a one-step shift along axis ``dim[i]``. ``'central'``
    and ``'backward'`` use the stencils :math:`\\tfrac{1}{2}(-1,0,1)` and
    :math:`(-1,1,0)`. ``'second_difference'`` uses the stencil
    :math:`(1,-2,1)`, i.e. the second-order finite difference along each axis.
    For input ``x`` with shape ``S``, ``op(x)`` returns a tensor with shape
    ``(len(dim), *S)`` where channel ``i`` corresponds to axis ``dim[i]``.
    Supported schemes are ``'forward'``, ``'backward'``, ``'central'``, and
    ``'second_difference'``. Boundary handling is controlled by ``pad_mode``
    (``'zeros'`` or ``'circular'``).
    """

    def __init__(
        self,
        dim: Sequence[int],
        mode: Literal['central', 'forward', 'backward', 'second_difference'] = 'forward',
        pad_mode: Literal['zeros', 'circular'] = 'zeros',
    ) -> None:
        """Initialize a finite-difference operator.

        Parameters
        ----------
        dim
            Axes along which finite differences are computed.
            The order defines the order of directional channels in the output.
        mode
            Finite-difference scheme. The
            ``'second_difference'`` mode computes one second-order directional
            difference per axis and does not sum across axes.
        pad_mode
            Boundary handling used during filtering.
            `'zeros'` maps to constant-zero padding, `'circular'` to periodic padding.

        Raises
        ------
        `ValueError`
            If `mode` is not one of `'central'`, `'forward'`, `'backward'`, or `'second_difference'`.
        """
        super().__init__()
        self.dim = dim
        self.pad_mode: Literal['constant', 'circular'] = 'constant' if pad_mode == 'zeros' else pad_mode
        if mode not in ('central', 'forward', 'backward', 'second_difference'):
            raise ValueError(f'mode should be one of (central, forward, backward, second_difference), not {mode}')
        self.mode = mode

    def _difference(self, x: torch.Tensor, dim: int, mode: str) -> torch.Tensor:
        """Calculate the finite difference along a single dimension."""
        n = x.shape[dim]
        match mode:
            case 'forward':
                return torch.diff(pad_nd(x, (0, 1), dims=(dim,), mode=self.pad_mode), dim=dim)
            case 'backward':
                return torch.diff(pad_nd(x, (1, 0), dims=(dim,), mode=self.pad_mode), dim=dim)
            case 'second_difference':
                return torch.diff(pad_nd(x, (1, 1), dims=(dim,), mode=self.pad_mode), n=2, dim=dim)
            case _:  # central
                x = pad_nd(x, (1, 1), dims=(dim,), mode=self.pad_mode)
                return (x.narrow(dim, 2, n) - x.narrow(dim, 0, n)) / 2

    def __call__(self, x: torch.Tensor | HasTensorData) -> tuple[torch.Tensor,]:
        """Apply directional finite differences.

        Computes one directional derivative per axis in `dim` and stacks the
        results along a new leading dimension.

        Parameters
        ----------
        x
            Input tensor from the operator domain.

        Returns
        -------
            Single tensor of shape `(len(dim), *x.shape)` containing directional
            finite differences in the same order as `dim`.
        """
        return super().__call__(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor,]:
        """Apply forward of FiniteDifferenceOp.

        .. note::
            Prefer calling the instance of the FiniteDifferenceOp operator as ``operator(x)`` over
            directly calling this method. See this PyTorch `discussion <https://discuss.pytorch.org/t/is-model-forward-x-the-same-as-model-call-x/33460/3>`_.
        """
        return (torch.stack([self._difference(x, dim, self.mode) for dim in self.dim]),)

    def adjoint(self, y: torch.Tensor) -> tuple[torch.Tensor,]:
        """Apply the adjoint of the finite-difference operator.

        Expects stacked directional components (as returned by `forward`), applies
        the per-direction adjoint, and sums across directions.

        Parameters
        ----------
        y
            Directional components stacked along the leading axis.
            `y.shape[0]` must equal `len(dim)`.

        Returns
        -------
            Tensor in the original domain shape.

        Raises
        ------
        ValueError
            If the leading dimension of `y` does not match `len(dim)`.
        """
        if y.shape[0] != len(self.dim):
            raise ValueError('First dimension of input tensor has to match the number of finite difference directions.')
        # Forward and backward differences are the negative adjoint of each other. The central difference is
        # antisymmetric and the second difference is symmetric.
        mode = {'forward': 'backward', 'backward': 'forward'}.get(self.mode, self.mode)
        result = torch.stack([self._difference(yi, dim, mode) for dim, yi in zip(self.dim, y, strict=True)]).sum(0)
        return (result if self.mode == 'second_difference' else -result,)
