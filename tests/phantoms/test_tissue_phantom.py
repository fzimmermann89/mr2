"""Tests for the tissue-fraction phantom."""

import pytest
import torch
from mr2.data import SpatialDimension
from mr2.phantoms import TissuePhantom, resample_fractions
from mr2.utils import RandomGenerator


def two_class_phantom(csm: bool = True, classnames: tuple[str, ...] = ('gry', 'fat')) -> TissuePhantom:
    """Create a phantom with grey matter on the left, white matter on the right and a mixed column in between."""
    fractions = torch.zeros(2, 2, 3, 4, 5)
    fractions[:, 0, :, :, :2] = 1
    fractions[:, 1, :, :, 3:] = 1
    fractions[:, :, :, :, 2] = 0.5
    fractions[:, :, 0] = 0  # air slice
    return TissuePhantom(
        fractions=fractions,
        m0=torch.tensor([[0.8, 0.6], [0.8, 0.6]]),
        r1=torch.tensor([[0.5, 1.0], [0.6, 1.1]]),
        r2=torch.tensor([[10.0, 14.0], [11.0, 15.0]]),
        r2prime=torch.tensor([[5.0, 6.0], [5.0, 6.0]]),
        adc=torch.tensor([[0.9e-9, 0.7e-9], [0.9e-9, 0.7e-9]]),
        chemical_shift=torch.tensor([[0.0, -440.0], [0.0, -440.0]]),
        b0=torch.full((2, 3, 4, 5), 10.0),
        b1=torch.ones(2, 3, 4, 5, dtype=torch.complex64),
        phase=torch.full((2, 3, 4, 5), 1j, dtype=torch.complex64),
        csm=torch.ones(2, 4, 3, 4, 5, dtype=torch.complex64) if csm else None,
        fov=SpatialDimension(0.03, 0.04, 0.05),
        classnames=classnames,
    )


def test_maps() -> None:
    """Test that rates are averaged weighted by fraction times proton density."""
    maps = two_class_phantom().maps()
    for key in ('m0', 'r1', 'r2', 'r2star', 't1', 't2', 't2star', 'adc', 'fat_fraction', 'b0', 'b1', 'tissueclass'):
        assert maps[key].shape == (2, 3, 4, 5)
    assert maps['csm'].shape == (2, 4, 3, 4, 5)
    assert maps['r1'][0, 1, 0, 0] == pytest.approx(0.5)
    assert maps['r1'][0, 1, 0, 4] == pytest.approx(1.0)
    weight_gm = 0.5 * 0.8 / (0.5 * 0.8 + 0.5 * 0.6)
    assert maps['r1'][0, 1, 0, 2] == pytest.approx(weight_gm * 0.5 + (1 - weight_gm) * 1.0)
    assert maps['t1'][0, 1, 0, 2] == pytest.approx(1 / maps['r1'][0, 1, 0, 2].item())
    assert maps['r2star'][1, 1, 0, 0] == pytest.approx(16.0)
    assert maps['fat_fraction'][0, 1, 0, 2] == pytest.approx(1 - weight_gm)
    assert maps['m0'][0, 1, 0, 2] == pytest.approx(0.7j)
    # air
    assert (maps['r1'][:, 0] == 0).all()
    assert (maps['t1'][:, 0] == 0).all()
    assert (maps['tissueclass'][:, 0] == -1).all()
    assert (maps['tissueclass'][:, 1:, :, :2] == 0).all()
    assert (maps['tissueclass'][:, 1:, :, 3:] == 1).all()
    # the mask excludes voxels next to air; neighbors outside the grid are ignored
    assert not maps['mask'][:, :2].any()
    assert maps['mask'][:, 2:].all()


def test_maps_without_coils() -> None:
    """Test that maps has no csm if the phantom has no coils."""
    assert 'csm' not in two_class_phantom(csm=False).maps()


def test_components_sum_to_maps() -> None:
    """Test that the components add up to the M0 map, with the chemical shift in their B0."""
    phantom = two_class_phantom()
    components = phantom.components()
    assert [c.name for c in components] == ['gry', 'fat']
    torch.testing.assert_close(sum(c.m0 for c in components), phantom.maps()['m0'])
    assert components[1].r1.shape == (2,)
    torch.testing.assert_close(components[1].b0, torch.full((2, 3, 4, 5), 10.0 - 440.0))
    torch.testing.assert_close(components[0].b0, phantom.b0)


def test_indexing() -> None:
    """Test that indexing selects samples."""
    phantom = two_class_phantom()
    first = phantom[1]
    assert first.batch_size == 1
    assert first.fractions.shape == (1, 2, 3, 4, 5)
    assert first.csm is not None
    assert first.csm.shape == (1, 4, 3, 4, 5)
    torch.testing.assert_close(first.r1, phantom.r1[1:])
    assert first.classnames == phantom.classnames
    assert phantom[[0, 1]].batch_size == 2
    assert phantom[torch.tensor(1)].fractions.shape == (1, 2, 3, 4, 5)
    assert phantom[-1].batch_size == 1


def test_classnames() -> None:
    """Test default class names and the check of their number."""
    assert [c.name for c in two_class_phantom(classnames=()).components()] == ['0', '1']
    with pytest.raises(ValueError, match='class names'):
        two_class_phantom(classnames=('gry',))


def test_voxel_size() -> None:
    """Test the voxel size."""
    assert two_class_phantom().voxel_size.zyx == pytest.approx((0.01, 0.01, 0.01))


@pytest.mark.parametrize('shape', [(5, 7, 9), (2, 3, 4), (3, 4, 5)])
def test_resample_fractions_conservative(shape: tuple[int, int, int]) -> None:
    """Test that resampling preserves the amount of each tissue and the bounds of the fractions."""
    fractions = RandomGenerator(0).float32_tensor((2, 3, 3, 4, 5))
    fractions = fractions / fractions.sum(1, keepdim=True)
    resampled = resample_fractions(fractions, shape)
    assert resampled.shape == (2, 3, *shape)
    torch.testing.assert_close(resampled.mean((-3, -2, -1)), fractions.mean((-3, -2, -1)))
    assert resampled.min() >= 0
    torch.testing.assert_close(resampled.sum(1), torch.ones(2, *shape))


def test_resample_fractions_integer() -> None:
    """Test that integer fractions are averaged as floats."""
    resampled = resample_fractions(torch.tensor([0, 1], dtype=torch.uint8), (1,))
    torch.testing.assert_close(resampled, torch.tensor([0.5]))


def test_resample_fractions_integer_factor() -> None:
    """Test that integer downsampling is block averaging."""
    fractions = RandomGenerator(1).float32_tensor((1, 4, 6, 8))
    expected = torch.nn.functional.avg_pool3d(fractions, 2)
    torch.testing.assert_close(resample_fractions(fractions, (2, 3, 4)), expected)


def test_resample_phantom() -> None:
    """Test resampling of the phantom."""
    phantom = two_class_phantom()
    resampled = phantom.resample(SpatialDimension(6, 8, 10))
    assert resampled.fractions.shape == (2, 2, 6, 8, 10)
    assert resampled.b0.shape == (2, 6, 8, 10)
    assert resampled.csm is not None
    assert resampled.csm.shape == (2, 4, 6, 8, 10)
    torch.testing.assert_close(resampled.phase, torch.full((2, 6, 8, 10), 1j, dtype=torch.complex64))
    torch.testing.assert_close(resampled.fractions.mean((-3, -2, -1)), phantom.fractions.mean((-3, -2, -1)))
    torch.testing.assert_close(resampled.r1, phantom.r1)
    assert resampled.voxel_size.zyx == pytest.approx((0.005, 0.005, 0.005))


def test_to_device() -> None:
    """Test that the phantom moves to another dtype like other mr2 dataclasses."""
    phantom = two_class_phantom().double()
    assert phantom.fractions.dtype == torch.float64
    assert phantom.b1.dtype == torch.complex128
