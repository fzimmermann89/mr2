"""Nuclear norm."""

from collections.abc import Callable
from math import prod

import torch

from mr2.operators.Functional import ElementaryProximableFunctional, throw_if_negative_or_complex
from mr2.utils.eigh import eigh
from mr2.utils.reshape import normalize_indices


def scale_singular_values(x: torch.Tensor, scale: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    r"""Multiply the singular values :math:`s` of the matrices :math:`X=USV^H` by `scale(s)`.

    As :math:`U S = X V`, the result is :math:`X V \mathrm{scale}(S) V^H`. The eigendecomposition
    :math:`X^H X = V S^2 V^H` of the small gram matrix is much faster than an SVD of many matrices on the GPU.
    It is calculated in double precision, as squaring loses the small singular values.
    """
    if x.shape[-2] < x.shape[-1]:
        return scale_singular_values(x.mH, scale).mH
    dtype = x.dtype
    x = x.to(torch.promote_types(dtype, torch.float64))
    s_squared, v = eigh(x.mH @ x)
    s = s_squared.clamp_min(torch.finfo(s_squared.dtype).tiny).sqrt()
    return (x @ ((v * scale(s).unsqueeze(-2)) @ v.mH)).to(dtype)


class NuclearNorm(ElementaryProximableFunctional):
    r"""Weighted nuclear norm on the last two input axes.

    For input ``(..., m, n)``, sum the singular values of each matrix after
    subtracting `target`, then sum the weighted norms over `dim`. For example,
    with ``(slices, patches, voxels, time)``, ``dim=1`` gives one value per
    slice, ``dim=()`` gives one per patch and slice, and ``dim=None`` gives a scalar.
    ``divide_by_n=True`` averages over the matrices along `dim` and scales both
    proximal mappings accordingly. ``keepdim=True`` retains all reduced axes
    with size one. Negative indices refer to the original input dimensions.

    Use `~mr2.operators.CasoratiOp` to arrange a series as a batch of matrices.

    Weights and proximal steps must broadcast to ``(..., 1, 1)`` without
    expanding the input batch shape. For input ``(B, m, n)``, use ``(B, 1, 1)``
    for per-matrix parameters. Entrywise weights or steps are unsupported.
    Complex and negative weights use their magnitude, as in `L1Norm`.
    """

    def _prepare(self, x: torch.Tensor) -> tuple[tuple[int, ...], torch.Tensor, torch.Tensor]:
        """Resolve the outer reduction and scale the per-matrix weights."""
        if x.ndim < 2:
            raise ValueError('NuclearNorm requires at least two input dimensions')
        outer = tuple(range(x.ndim - 2)) if self.dim is None else normalize_indices(x.ndim, self.dim)
        if any(d >= x.ndim - 2 for d in outer):
            raise ValueError('dim must exclude the last two matrix dimensions')
        weight = torch.broadcast_to(self.weight.abs().to(x.device), (*x.shape[:-2], 1, 1))
        if self.divide_by_n:
            count = prod(x.shape[d] for d in outer)
            if count == 0:
                raise ValueError('Cannot average over zero matrices')
            weight = weight / count
        target = torch.broadcast_to(self.target.to(x.device), x.shape)
        return outer, weight, target

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        """Compute weighted sums of singular values.

        Parameters
        ----------
        x
            Real or complex input of shape ``(..., m, n)``.

        Returns
        -------
            Sum or mean of the weighted matrix norms along `dim`.
        """
        return super().__call__(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        """Apply forward of NuclearNorm.

        .. note::
            Prefer calling the instance of the NuclearNorm as ``operator(x)`` over directly calling this method.
            See this PyTorch `discussion <https://discuss.pytorch.org/t/is-model-forward-x-the-same-as-model-call-x/33460/3>`_.
        """
        outer, weight, target = self._prepare(x)
        value = torch.linalg.svdvals(x - target).sum(-1) * weight[..., 0, 0]
        if outer:
            value = value.sum(dim=outer, keepdim=self.keepdim)
        return (value[..., None, None] if self.keepdim else value,)

    def prox(self, x: torch.Tensor, sigma: torch.Tensor | float = 1.0) -> tuple[torch.Tensor]:
        """Apply singular-value soft thresholding about ``target``.

        Parameters
        ----------
        x
            Real or complex input of shape ``(..., m, n)``.
        sigma
            Nonnegative real scalar or per-matrix step, with trailing singleton
            matrix axes. Zero steps return the corresponding input matrices.

        Returns
        -------
            Proximal mapping with the same shape as the input.
        """
        throw_if_negative_or_complex(sigma)
        _, weight, target = self._prepare(x)
        sigma = sigma.to(device=x.device) if isinstance(sigma, torch.Tensor) else x.real.new_tensor(sigma)
        threshold = weight * torch.broadcast_to(sigma, weight.shape)
        diff = x - target
        diff = diff.to(torch.result_type(diff, threshold))
        result = scale_singular_values(diff, lambda s: torch.relu(1 - threshold[..., 0] / s)) + target
        return (torch.where(threshold == 0, x, result),)

    def prox_convex_conj(self, x: torch.Tensor, sigma: torch.Tensor | float = 1.0) -> tuple[torch.Tensor]:
        r"""Project ``x - sigma * target`` onto the spectral-norm ball.

        The ball radius is the absolute weight, divided by the number of matrices
        along `dim` when ``divide_by_n=True``. Zero steps return the input,
        including outside the conjugate domain, as in `L21Norm`.

        Parameters
        ----------
        x
            Real or complex input of shape ``(..., m, n)``.
        sigma
            Nonnegative real scalar or per-matrix step, with trailing singleton
            matrix axes.

        Returns
        -------
            Proximal mapping of the convex conjugate, with the input shape.
        """
        throw_if_negative_or_complex(sigma)
        _, radius, target = self._prepare(x)
        sigma = sigma.to(device=x.device) if isinstance(sigma, torch.Tensor) else x.real.new_tensor(sigma)
        step = torch.broadcast_to(sigma, radius.shape)
        diff = x - step * target
        diff = diff.to(torch.result_type(diff, radius))
        projected = scale_singular_values(diff, lambda s: torch.clamp_max(radius[..., 0] / s, 1))
        return (torch.where(step == 0, x, projected),)
