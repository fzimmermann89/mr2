"""Tests the iterative Walsh algorithm."""

import pytest
import torch
from mr2.algorithms.csm import espirit, inati
from mr2.data import SpatialDimension
from mr2.utils import RandomGenerator
from tests import relative_image_difference
from tests.algorithms.csm.conftest import multi_coil_image


def test_inati(ellipse_phantom, random_kheader):
    """Test the Inati method."""
    idata, csm_ref = multi_coil_image(n_coils=4, ph_ellipse=ellipse_phantom, random_kheader=random_kheader)

    # Estimate coil sensitivity maps.
    # inati should be applied for each other dimension separately
    smoothing_width = SpatialDimension(z=1, y=5, x=5)
    csm = inati(idata.data[0, ...], smoothing_width)

    # Phase is only relative in csm calculation, therefore only the abs values are compared.
    assert relative_image_difference(torch.abs(csm), torch.abs(csm_ref[0, ...])) <= 0.01


def test_inati_requires_positive_iterations() -> None:
    """Test that Inati validates the number of iterations."""
    coil_img = torch.ones(2, 1, 4, 4, dtype=torch.complex64)

    with pytest.raises(ValueError, match='n_iterations must be at least 1'):
        inati(coil_img, smoothing_width=1, n_iterations=0)


def test_inati_extrapolates_to_low_signal_regions() -> None:
    """Test that Inati extrapolation fills low-signal regions with normalized CSMs."""
    coil_img = torch.ones(2, 1, 16, 16, dtype=torch.complex64)
    coil_img[:, :, :, 8:] = 0

    csm = inati(coil_img, smoothing_width=5, n_iterations=1, extrapolate=True)

    torch.testing.assert_close(csm.abs().square().sum(dim=0).sqrt(), torch.ones(1, 16, 16))
    assert torch.isfinite(csm).all()


@pytest.mark.parametrize('method', ['inati', 'espirit'])
def test_csm_estimation_gradient(method: str) -> None:
    """The gradient with respect to the coil images or the calibration data matches finite differences."""
    x, direction = RandomGenerator(0).complex128_tensor((2, 3, 1, 9, 9))

    def f(x: torch.Tensor) -> torch.Tensor:
        if method == 'inati':
            csm = inati(x, smoothing_width=3, n_iterations=2)
        else:
            csm = espirit(x, SpatialDimension(1, 9, 9), kernel_width=3, singular_value_threshold=0.65, crop_threshold=0)
        return csm[1, 0, 4, 4].real

    x.requires_grad_()
    (gradient,) = torch.autograd.grad(f(x), x)
    with torch.no_grad():
        expected = (f(x + 1e-6 * direction) - f(x - 1e-6 * direction)) / 2e-6
    torch.testing.assert_close(torch.vdot(gradient.flatten(), direction.flatten()).real, expected, atol=1e-6, rtol=1e-4)
