"""Random B0 map generation."""

from functools import lru_cache
from math import isqrt, pi, sqrt

import torch

from mr2.data.SpatialDimension import SpatialDimension
from mr2.utils.RandomGenerator import RandomGenerator


@lru_cache(maxsize=16)
def _sh_monomial_matrix(max_degree: int) -> torch.Tensor:
    """Build ``(n_coefficients, p, p, p)`` tensor mapping real SH to ``z^a y^b x^c`` monomials."""
    p = max_degree + 1
    with torch.inference_mode(False):
        basis = torch.zeros((p * p, p, p, p), dtype=torch.float64)
        w_mm = torch.zeros((p, p), dtype=torch.complex128)
        w_mm[0, 0] = 1.0

        for order in range(max_degree + 1):
            if order > 0:
                w_next = torch.zeros_like(w_mm)
                w_next[:, 1:] = w_mm[:, :-1]
                w_next[1:, :] += 1j * w_mm[:-1, :]
                w_mm = sqrt((2 * order - 1) / (2 * order)) * w_next

            w_prev2: torch.Tensor | None = None
            w_prev1 = torch.zeros((p, p, p), dtype=torch.complex128)
            w_prev1[0] = w_mm
            for degree in range(order, max_degree + 1):
                if degree == order:
                    w_lm = w_prev1
                else:
                    w_lm = torch.zeros_like(w_prev1)
                    w_lm[1:] = ((2 * degree - 1) / sqrt(degree * degree - order * order)) * w_prev1[:-1]
                    if w_prev2 is not None:
                        c2 = sqrt(((degree - 1) ** 2 - order * order) / (degree * degree - order * order))
                        w_lm[2:] -= c2 * w_prev2[:-2]
                        w_lm[:, 2:] -= c2 * w_prev2[:, :-2]
                        w_lm[:, :, 2:] -= c2 * w_prev2[:, :, :-2]

                norm = sqrt((2 * degree + 1) / ((4 if order == 0 else 2) * pi))
                basis[degree * degree + degree + order] = norm * w_lm.real
                if order > 0:
                    basis[degree * degree + degree - order] = norm * w_lm.imag
                w_prev2, w_prev1 = w_prev1, w_lm

        return basis[1:].float()


def random_b0_sh_coefficients(
    max_degree: int = 3,
    sigma: float = 1000.0,
    scaling_power: float = -1.0,
    seed: int | None = None,
) -> torch.Tensor:
    """Sample coefficients for a real spherical-harmonic B0 map.

    Parameters
    ----------
    max_degree
        Maximum spherical harmonic degree.
    sigma
        Standard deviation of the degree-one coefficients. This sets the unit of the coefficients and resulting map.
    scaling_power
        Exponent controlling the standard deviation for degree ``n`` as ``sigma * n**scaling_power``.
    seed
        Random seed.

    Returns
    -------
    coefficients
        Coefficients in degree-major order, excluding the constant term.
    """
    if max_degree < 0:
        raise ValueError('max_degree must be non-negative.')
    degrees = torch.arange(1, max_degree + 1)
    scales = (sigma * degrees.float() ** scaling_power).repeat_interleave(2 * degrees + 1)
    return RandomGenerator(seed).randn_tensor(scales.shape, torch.float32) * scales


def b0map_from_sh_coefficients(
    shape: SpatialDimension[int],
    fov: SpatialDimension[float],
    coefficients: torch.Tensor,
) -> torch.Tensor:
    """Evaluate a real spherical-harmonic B0 map on a Cartesian grid.

    Parameters
    ----------
    shape
        Grid dimensions.
    fov
        Field of view in meters (fov_z, fov_y, fov_x).
    coefficients
        Coefficients of shape ``(..., C)`` in the order returned by :func:`random_b0_sh_coefficients`, where
        ``C = (max_degree + 1)**2 - 1``. The output has the same unit and device as these coefficients.

    Returns
    -------
    b0_map
        Float32 B0 field map with dimensions ``(..., z, y, x)``, in the unit of ``coefficients``.
    """
    if coefficients.ndim < 1:
        raise ValueError('coefficients must be at least one-dimensional.')
    n_coefficients = coefficients.shape[-1]
    max_degree = isqrt(n_coefficients + 1) - 1
    if (max_degree + 1) ** 2 - 1 != n_coefficients:
        raise ValueError('The number of coefficients must be (max_degree + 1)**2 - 1.')

    max_fov = float(max(fov.zyx))
    if max_fov <= 0:
        raise ValueError('At least one fov dimension must be positive.')

    coeffs = coefficients.to(dtype=torch.float32)
    device = coeffs.device
    exps = torch.arange(max_degree + 1, device=device)
    pz, py, px = (
        torch.linspace(-float(f) / max_fov, float(f) / max_fov, int(n), dtype=torch.float32, device=device)[:, None]
        ** exps
        for f, n in zip(fov.zyx, shape.zyx, strict=True)
    )
    mono = torch.einsum('...n,nabc->...abc', coeffs, _sh_monomial_matrix(max_degree).to(device=device))
    return torch.einsum('...abc,za,yb,xc->...zyx', mono, pz, py, px)


def random_b0map(
    shape: SpatialDimension[int],
    fov: SpatialDimension[float],
    l_max: int = 3,
    sigma_ppm: float = 1000.0,
    seed: int | None = None,
) -> torch.Tensor:
    """Simulate B0 inhomogeneity map via randomized spherical harmonics.

    Parameters
    ----------
    shape
        Grid dimensions
    fov
        Field of view in meters (fov_z, fov_y, fov_x).
    l_max
        Maximum spherical harmonic degree.
    sigma_ppm
        Std of inhomogeneity in ppm.
    seed
        Random seed.

    Returns
    -------
    b0_map
        (z, y, x) B0 field map in ppm.
    """
    coefficients = random_b0_sh_coefficients(max_degree=l_max, sigma=sigma_ppm, seed=seed)
    return b0map_from_sh_coefficients(shape, fov, coefficients)
