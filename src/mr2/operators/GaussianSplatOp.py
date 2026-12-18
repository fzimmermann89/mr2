"""Separable 2D and 3D Gaussian representations in image space and k-space."""

from math import pi, prod, sqrt

import torch

from mr2.data.KTrajectory import KTrajectory
from mr2.data.SpatialDimension import SpatialDimension
from mr2.operators.Operator import Operator


def _synthesize(coefficients: torch.Tensor, factors: list[torch.Tensor]) -> torch.Tensor:
    """Contract the blob dimension without forming a full image per blob."""
    y, x = factors[-2:]
    weighted = coefficients.unsqueeze(-2) * y.unsqueeze(-3)
    if len(factors) == 3:
        # Combine z and y into the row dimension of a single matrix product.
        weighted = (weighted.unsqueeze(-3) * factors[0][..., None, :, None, :]).flatten(-3, -2)
    result = weighted @ x.to(weighted.dtype).mT.unsqueeze(-3)
    return result.unflatten(-2, (-1, y.shape[-2]))


class GaussianSplatOp(Operator[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor]]):
    """Sample unit-integral, axis-aligned Gaussians on a centered pixel grid."""

    def __init__(self, recon_matrix: SpatialDimension[int]) -> None:
        """Set the output grid.

        Parameters
        ----------
        recon_matrix
            Image dimensions. A singleton z dimension selects 2D blobs.
        """
        super().__init__()
        self.z = torch.arange(recon_matrix.z) - recon_matrix.z // 2 if recon_matrix.z > 1 else None
        self.y = torch.arange(recon_matrix.y) - recon_matrix.y // 2
        self.x = torch.arange(recon_matrix.x) - recon_matrix.x // 2

    def __call__(self, coefficients: torch.Tensor, centers: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor]:
        """Render Gaussian blobs with shared geometry across coils.

        Parameters
        ----------
        coefficients
            Integrated intensities of shape `(... coils blobs)`.
        centers
            Centers relative to the central pixel, in pixels, of shape `(... ndim blobs)` in (z,) y, x order.
        sigma
            Positive standard deviations in pixels, of shape `(... ndim blobs)` in (z,) y, x order.

        Returns
        -------
            Image of shape `(... coils z y x)`. Blobs are truncated at the image boundary.
        """
        return super().__call__(coefficients, centers, sigma)

    def forward(self, coefficients: torch.Tensor, centers: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor]:
        """Evaluate the one-dimensional Gaussian factors."""
        factors = []
        axes = (self.y, self.x) if self.z is None else (self.z, self.y, self.x)
        for axis, center, width in zip(axes, centers.unbind(-2), sigma.unbind(-2), strict=True):
            offset = axis[:, None] - center.unsqueeze(-2)
            width = width.unsqueeze(-2)
            factors.append(torch.exp(-0.5 * (offset / width).square()) / (sqrt(2 * pi) * width))
        return (_synthesize(coefficients, factors),)


class GaussianSplatKSpaceOp(Operator[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor]]):
    """Evaluate the continuous Fourier transform of the blobs in `GaussianSplatOp`.

    Uses the orthonormal scaling of `FourierOp`. Unlike an FFT of sampled blobs,
    this model has no truncation at image boundaries or aliasing of narrow Gaussians.
    """

    def __init__(self, encoding_matrix: SpatialDimension[int], traj: KTrajectory) -> None:
        """Set the sampling coordinates.

        Parameters
        ----------
        encoding_matrix
            Encoded matrix used for frequency and amplitude normalization.
        traj
            Separable trajectory with kz, ky and kx along k2, k1 and k0, in grid units.
        """
        super().__init__()
        if (
            traj.kz.shape[-2:] != (1, 1)
            or traj.ky.shape[-3::2] != (1, 1)
            or traj.kx.shape[-3:-1] != (1, 1)
            or (encoding_matrix.z == 1 and (traj.shape[-3] != 1 or traj.kz.any()))
        ):
            raise ValueError('Expected a separable trajectory with kz, ky and kx along k2, k1 and k0.')
        self.kz = traj.kz[..., 0, :, 0, 0] if encoding_matrix.z > 1 else None
        self.ky = traj.ky[..., 0, 0, :, 0]
        self.kx = traj.kx[..., 0, 0, 0, :]
        self.shape: tuple[int, ...] = encoding_matrix.zyx if self.kz is not None else encoding_matrix.zyx[1:]

    def __call__(self, coefficients: torch.Tensor, centers: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor]:
        """Predict k-space directly from Gaussian parameters.

        Parameters
        ----------
        coefficients
            Integrated intensities of shape `(... coils blobs)`.
        centers
            Centers relative to the central pixel, in pixels, of shape `(... ndim blobs)` in (z,) y, x order.
        sigma
            Positive standard deviations in pixels, of shape `(... ndim blobs)` in (z,) y, x order.

        Returns
        -------
            Complex k-space of shape `(... coils k2 k1 k0)`.
        """
        return super().__call__(coefficients, centers, sigma)

    def forward(self, coefficients: torch.Tensor, centers: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor]:
        """Evaluate the Fourier envelope and phase along each axis."""
        factors = []
        axes = (self.ky, self.kx) if self.kz is None else (self.kz, self.ky, self.kx)
        dtype = torch.promote_types(centers.dtype, sigma.dtype)
        for k, size, center, width in zip(axes, self.shape, centers.unbind(-2), sigma.unbind(-2), strict=True):
            omega = (2 * pi / size) * k.to(dtype).unsqueeze(-1)
            decay = -0.5 * (omega * width.unsqueeze(-2)).square()
            factors.append(torch.complex(decay, -omega * center.unsqueeze(-2)).exp())
        return (_synthesize(coefficients, factors) / sqrt(prod(self.shape)),)
