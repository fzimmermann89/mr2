"""Casorati matrix operator."""

from collections.abc import Sequence
from math import prod

import torch

from mr2.operators.IdentityOp import IdentityOp
from mr2.operators.LinearOperator import LinearOperator
from mr2.utils import reshape_broadcasted
from mr2.utils.typing import HasTensorData


class CasoratiOp(LinearOperator):
    """Arrange a tensor as a batch of Casorati matrices.

    For example, ``CasoratiOp(dim=0, domain_size=(ny, nx))`` maps images of shape
    ``(time, slice, ny, nx)`` to ``(slice, ny * nx, time)``. The adjoint restores
    the original layout, even if a projection has changed the number of columns.
    """

    def __init__(self, dim: int, domain_size: Sequence[int], joint_dims: Sequence[int] | None = None) -> None:
        """Initialize the Casorati operator.

        Parameters
        ----------
        dim
            Input dimension indexing matrix columns, e.g. time or coils.
        domain_size
            Sizes of the dimensions combined into rows, in the order given by `joint_dims`.
        joint_dims
            Input dimensions to flatten into rows. Defaults to the last ``len(domain_size)``
            dimensions. All remaining dimensions keep their relative order as batch dimensions.
        """
        super().__init__()
        self.domain_size = tuple(domain_size)
        if any(size < 0 for size in self.domain_size):
            raise ValueError('domain_size must contain nonnegative sizes')
        if joint_dims is None:
            joint_dims = range(-len(domain_size), 0)
        if len(joint_dims) != len(self.domain_size):
            raise ValueError('joint_dims and domain_size must have the same length')
        self._source = (*joint_dims, dim)
        self._destination = tuple(range(-len(self._source), 0))

    def __call__(self, x: torch.Tensor | HasTensorData) -> tuple[torch.Tensor]:
        """Arrange the input as Casorati matrices.

        Parameters
        ----------
        x
            Tensor with the specified sizes along `joint_dims`.

        Returns
        -------
            Matrices of shape ``(*batch, prod(domain_size), columns)``.
        """
        return super().__call__(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        """Form matrices of shape ``(*batch, prod(domain_size), columns)``."""
        x = x.movedim(self._source, self._destination)
        batch_ndim = x.ndim - len(self._source)
        if x.shape[batch_ndim:-1] != self.domain_size:
            raise ValueError('Input shape along joint_dims must match domain_size')
        return (reshape_broadcasted(x, *x.shape[:batch_ndim], prod(self.domain_size), x.shape[-1]),)

    def adjoint(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        """Split the rows and restore the original dimension order."""
        if x.ndim < 2 or x.shape[-2] != prod(self.domain_size):
            raise ValueError('Expected matrices with prod(domain_size) rows')
        x = x.reshape(*x.shape[:-2], *self.domain_size, x.shape[-1])
        return (x.movedim(self._destination, self._source),)

    @property
    def gram(self) -> IdentityOp:
        """Rearranging entries preserves inner products."""
        return IdentityOp()
