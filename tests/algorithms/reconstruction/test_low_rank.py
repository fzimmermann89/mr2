"""Numerical tests for global and locally low-rank reconstruction."""

import pytest
import torch
from mr2.algorithms.optimizers.pdhg import PDHGStatus
from mr2.algorithms.reconstruction import LowRankReconstruction
from mr2.data import KData, KHeader, SpatialDimension
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.operators import FastFourierOp, IdentityOp, SensitivityOp
from mr2.utils import RandomGenerator


def _kdata(data: torch.Tensor) -> KData:
    """Create Cartesian data with matching spatial metadata."""
    matrix = SpatialDimension(*data.shape[-3:])
    fov = SpatialDimension(1.0, 1.0, 1.0)
    return KData(KHeader(matrix, matrix, fov, fov), data, KTrajectoryCartesian.fullysampled(matrix)).to(data.device)


@pytest.mark.parametrize('patch_size', [None, (2, 3, 5)])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_volume_thresholding(patch_size: tuple[int, ...] | None, device: str) -> None:
    """Full Fourier sampling gives singular-value shrinkage per slice group and coil."""
    image = RandomGenerator(seed=0).randn_tensor((3, 2, 2, 2, 3, 5), dtype=torch.complex128, device=device)
    fourier = FastFourierOp()
    data = _kdata(fourier(image)[0])
    reconstruction = LowRankReconstruction(
        fourier_op=fourier, csm=None, series_dim=0, regularization_weight=1.5, patch_size=patch_size, max_iterations=60
    ).to(device)
    matrices = image.movedim(0, -1).flatten(2, 4)
    u, s, vh = torch.linalg.svd(matrices, full_matrices=False)
    expected = (u * (s - 1.5).relu().unsqueeze(-2)) @ vh
    actual = reconstruction(data).data.movedim(0, -1).flatten(2, 4)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('ndim', [2, 3])
def test_overlapping_patches(ndim: int) -> None:
    """Construct data whose exact minimizer is known from the patch penalty gradient."""
    image = RandomGenerator(seed=0).randn_tensor((2, 3, 1, 3, 5, 6), dtype=torch.complex64).requires_grad_()
    # Centering the 5x6 image on a 5x7 grid adds one zero column on the right.
    padded = torch.nn.functional.pad(image, (0, 1))
    patches = padded
    for _ in range(ndim):
        patches = patches.unfold(-ndim, 3, 2)
    matrices = patches.movedim(1, -ndim - 1).flatten(-ndim)
    penalty = 0.3 * torch.linalg.svdvals(matrices).sum()
    (gradient,) = torch.autograd.grad(penalty, image)
    data = _kdata(image.detach() + gradient)
    reconstruction = LowRankReconstruction(
        fourier_op=IdentityOp(),
        csm=None,
        series_dim=-5,
        regularization_weight=0.3,
        patch_size=(3,) * ndim,
        stride=(2,) * ndim,
        max_iterations=100,
    )
    torch.testing.assert_close(reconstruction(data).data, image.detach(), atol=2e-5, rtol=2e-5)


def test_coil_combination() -> None:
    """With zero penalty the automatically configured acquisition recovers the coil-combined series."""
    image = RandomGenerator(seed=0).randn_tensor((3, 1, 1, 6, 8), dtype=torch.complex64)
    csm = SensitivityOp(torch.tensor([0.6, 0.8j]).reshape(2, 1, 1, 1))
    data = _kdata((FastFourierOp() @ csm)(image)[0])
    reconstruction = LowRankReconstruction(data, csm=csm, series_dim=0, regularization_weight=0, max_iterations=40)
    torch.testing.assert_close(reconstruction(data).data, image)


def test_callback() -> None:
    """The callback can inspect the scalar objective and stop on the first update."""
    data = _kdata(RandomGenerator(seed=0).randn_tensor((3, 1, 1, 4, 4), dtype=torch.complex64))
    statuses: list[PDHGStatus] = []

    def stop(status: PDHGStatus) -> bool:
        statuses.append(status)
        return False

    reconstruction = LowRankReconstruction(
        fourier_op=IdentityOp(), csm=None, series_dim=0, regularization_weight=0.2, patch_size=(2, 2), callback=stop
    )
    image = reconstruction(data).data
    (status,) = statuses
    torch.testing.assert_close(status['solution'][0], image)
    matrices = image.reshape(3, 2, 2, 2, 2).permute(1, 3, 0, 2, 4).flatten(-2)
    expected = 0.5 * (image - data.data).abs().square().sum() + 0.2 * torch.linalg.svdvals(matrices).sum()
    torch.testing.assert_close(status['objective'](image), expected)


def test_invalid_dimensions(fully_sampled_kdata: KData) -> None:
    """Reject series on coils and strides that leave gaps."""
    with pytest.raises(ValueError, match='series_dim'):
        LowRankReconstruction(fourier_op=IdentityOp(), csm=None, series_dim=-4, regularization_weight=1)(
            fully_sampled_kdata
        )
    with pytest.raises(ValueError, match='stride'):
        LowRankReconstruction(
            fourier_op=IdentityOp(), csm=None, series_dim=0, regularization_weight=1, patch_size=(2, 2), stride=(3, 1)
        )
