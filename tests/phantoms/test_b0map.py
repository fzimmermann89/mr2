"""Tests for B0 map generation."""

from math import isqrt

import pytest
import torch
from mr2.data import SpatialDimension
from mr2.phantoms.b0map import b0map_from_sh_coefficients, random_b0_sh_coefficients, random_b0map
from scipy.special import sph_harm_y


def _scipy_b0map_reference(
    shape: SpatialDimension[int],
    fov: SpatialDimension[float],
    coefficients: torch.Tensor,
) -> torch.Tensor:
    """Reference SciPy sph_harm_y evaluation in float64."""
    max_degree = isqrt(coefficients.numel() + 1) - 1
    r_ref = max(fov.zyx) / 2
    z, y, x = torch.meshgrid(
        torch.linspace(-fov.z / 2, fov.z / 2, shape.z, dtype=torch.float64),
        torch.linspace(-fov.y / 2, fov.y / 2, shape.y, dtype=torch.float64),
        torch.linspace(-fov.x / 2, fov.x / 2, shape.x, dtype=torch.float64),
        indexing='ij',
    )
    r = torch.sqrt(x**2 + y**2 + z**2)
    theta = torch.arccos(torch.clamp(z / torch.where(r > 0, r, torch.ones_like(r)), -1.0, 1.0)).numpy()
    phi = torch.atan2(y, x).numpy()

    b0_map = torch.zeros(shape.zyx, dtype=torch.float64)
    index = 0
    for degree in range(1, max_degree + 1):
        for order in range(-degree, degree + 1):
            if order > 0:
                harmonic = (-1) ** order * 2**0.5 * sph_harm_y(degree, order, theta, phi).real
            elif order == 0:
                harmonic = sph_harm_y(degree, 0, theta, phi).real
            else:
                harmonic = (-1) ** order * 2**0.5 * sph_harm_y(degree, -order, theta, phi).imag
            b0_map += coefficients[index] * (r / r_ref) ** degree * torch.from_numpy(harmonic)
            index += 1
    return b0_map


@pytest.mark.parametrize(('coefficient', 'axis'), [(0, 1), (1, 0), (2, 2)])
def test_b0map_degree_one(coefficient: int, axis: int) -> None:
    """Degree-one solid harmonics are proportional to y, z and x."""
    coordinates = torch.meshgrid(*([torch.linspace(-1, 1, 3)] * 3), indexing='ij')
    actual = b0map_from_sh_coefficients(
        SpatialDimension(3, 3, 3), SpatialDimension(2.0, 2.0, 2.0), torch.eye(3)[coefficient]
    )
    expected = coordinates[axis] * (3 / (4 * torch.pi)) ** 0.5
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ('shape', 'fov'),
    [
        (SpatialDimension(1, 16, 16), SpatialDimension(0.0, 1.0, 1.0)),
        (SpatialDimension(7, 9, 11), SpatialDimension(0.07, 0.09, 0.11)),
    ],
    ids=['2d_fov_z_zero', '3d_asymmetric'],
)
@pytest.mark.parametrize('max_degree', [0, 1, 2, 4, 6])
def test_b0map_matches_scipy_reference(
    shape: SpatialDimension[int],
    fov: SpatialDimension[float],
    max_degree: int,
) -> None:
    """Evaluation matches SciPy sph_harm_y on 2D and 3D grids."""
    coefficients = random_b0_sh_coefficients(max_degree=max_degree, sigma=100.0, seed=10 + max_degree)
    expected = _scipy_b0map_reference(shape, fov, coefficients).float()
    actual = b0map_from_sh_coefficients(shape, fov, coefficients)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)


def test_random_b0map_from_coefficients() -> None:
    """Sampling and evaluating coefficients agrees with the convenience function."""
    shape = SpatialDimension(1, 8, 6)
    fov = SpatialDimension(1e-3, 8e-3, 6e-3)
    coefficients = random_b0_sh_coefficients(max_degree=3, sigma=100, seed=4)

    actual = b0map_from_sh_coefficients(shape, fov, coefficients)
    expected = random_b0map(shape, fov, l_max=3, sigma_ppm=100, seed=4)

    assert coefficients.shape == (15,)
    assert actual.shape == shape.zyx
    torch.testing.assert_close(actual, expected)


def test_b0map_batched_and_autograd() -> None:
    """Batched evaluation matches stacked single calls and supports autograd."""
    shape = SpatialDimension(3, 5, 7)
    fov = SpatialDimension(0.3, 0.5, 0.7)
    batch_coeffs = torch.stack([random_b0_sh_coefficients(max_degree=3, sigma=50.0, seed=i) for i in range(4)])

    batched = b0map_from_sh_coefficients(shape, fov, batch_coeffs)
    expected = torch.stack([b0map_from_sh_coefficients(shape, fov, c) for c in batch_coeffs])
    torch.testing.assert_close(batched, expected, atol=1e-4, rtol=1e-5)

    coeffs = batch_coeffs[0].detach().clone().requires_grad_(True)
    b0map_from_sh_coefficients(shape, fov, coeffs).pow(2).sum().backward()
    assert coeffs.grad is not None
    assert coeffs.grad.shape == coeffs.shape


@pytest.mark.cuda
def test_b0map_cuda() -> None:
    """CUDA evaluation matches CPU and preserves device and dtype."""
    shape = SpatialDimension(6, 8, 10)
    fov = SpatialDimension(0.6, 0.8, 1.0)
    coeffs = random_b0_sh_coefficients(max_degree=4, sigma=50.0, seed=0)

    actual = b0map_from_sh_coefficients(shape, fov, coeffs.cuda())
    expected = b0map_from_sh_coefficients(shape, fov, coeffs)

    assert actual.device.type == 'cuda'
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)


def test_random_b0_sh_coefficients_degree_scaling() -> None:
    """Degree scaling changes each coefficient using its degree."""
    unscaled = random_b0_sh_coefficients(max_degree=2, sigma=1, scaling_power=0, seed=2)
    scaled = random_b0_sh_coefficients(max_degree=2, sigma=1, scaling_power=-2, seed=2)

    torch.testing.assert_close(scaled[:3], unscaled[:3])
    torch.testing.assert_close(scaled[3:], unscaled[3:] / 4)


@pytest.mark.parametrize('coefficients', [torch.tensor(1.0), torch.ones(4)])
def test_b0map_from_invalid_coefficients(coefficients: torch.Tensor) -> None:
    """Invalid coefficient layouts are rejected."""
    with pytest.raises(ValueError):
        b0map_from_sh_coefficients(SpatialDimension(1, 2, 2), SpatialDimension(1.0, 1.0, 1.0), coefficients)


def test_random_b0_sh_coefficients_invalid_degree() -> None:
    """A negative spherical-harmonic degree is rejected."""
    with pytest.raises(ValueError, match='max_degree'):
        random_b0_sh_coefficients(max_degree=-1)
