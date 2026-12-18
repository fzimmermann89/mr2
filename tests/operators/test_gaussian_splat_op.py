"""Tests for the Gaussian image and k-space representations."""

import pytest
import torch
from mr2.data import SpatialDimension
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.operators import FourierOp, GaussianSplatKSpaceOp, GaussianSplatOp
from mr2.utils import RandomGenerator


@pytest.mark.parametrize('nz', [1, 45])
def test_gaussian_fourier(nz: int) -> None:
    """Well-sampled shifted blobs agree in both domains, including their derivatives."""
    matrix = SpatialDimension(nz, 55, 64)
    traj = KTrajectoryCartesian.fullysampled(matrix)
    coefficients = torch.tensor([[[1j, 2], [1, -0.5j], [2j, 1j]]], dtype=torch.complex128, requires_grad=True)
    ndim = 2 if nz == 1 else 3
    centers = torch.tensor([[[0.8, -1.2], [1.5, 2.8], [-3.1, 0.6]]], dtype=torch.float64)[:, -ndim:].requires_grad_()
    sigma = torch.tensor([[[2.4, 2.5], [2.5, 2.6], [2.7, 2.4]]], dtype=torch.float64)[:, -ndim:].requires_grad_()
    parameters = coefficients, centers, sigma
    sampled = FourierOp(matrix, matrix, traj) @ GaussianSplatOp(matrix)
    analytic = GaussianSplatKSpaceOp(matrix, traj)
    (expected,) = sampled(*parameters)
    (actual,) = analytic(*parameters)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn(actual.shape, dtype=actual.dtype, generator=RandomGenerator(7).generator)
    gradients = torch.autograd.grad(actual, parameters, probe)
    torch.testing.assert_close(gradients, torch.autograd.grad(expected, parameters, probe))
