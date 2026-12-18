"""Tests for scan-specific Gaussian fitting."""

import pytest
import torch
from mr2.algorithms.optimizers.OptimizerStatus import OptimizerStatus
from mr2.algorithms.reconstruction import GaussianSplatReconstruction
from mr2.data import CsmData, IData, KData


@pytest.mark.parametrize('analytic', [True, False])
def test_gaussian_fit(fully_sampled_kdata: KData, analytic: bool) -> None:
    """Fitting reduces the image error and combines the fitted coils with Walsh maps."""
    history: list[OptimizerStatus] = []
    recon = GaussianSplatReconstruction(
        fully_sampled_kdata, analytic=analytic, n_gaussians=24, max_iterations=15, seed=7, callback=history.append
    )
    (target,) = recon.fourier_op.H(fully_sampled_kdata.data)
    with torch.no_grad():
        combined = recon(fully_sampled_kdata)

    (first,) = history[0]['solution']
    (last,) = history[-1]['solution']
    assert (last - target).norm() < (first - target).norm()
    coils = IData(data=last, header=combined.header)
    (expected,) = CsmData.from_idata_walsh(coils).as_operator().H(last)
    torch.testing.assert_close(combined.data, expected)
