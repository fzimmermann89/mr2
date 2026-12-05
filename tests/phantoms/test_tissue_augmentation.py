"""Tests for the batched augmentation of tissue fractions."""

import dataclasses
from typing import Any

import pytest
import torch
from mr2.data import SpatialDimension
from mr2.phantoms import (
    AffineConfig,
    B0Config,
    DeformationConfig,
    LesionConfig,
    TissuePhantomAugmentation,
    susceptibility_b0,
)
from mr2.phantoms.tissue_augmentation import BRAINWEB_CLASSES, GAMMA_BAR, _jacobian_determinant, shim

SHAPE = (24, 28, 24)
VOXEL = 0.004


def synthetic_head(batch_size: int = 2) -> torch.Tensor:
    """Create uint8 BrainWeb-like fractions: nested shells of tissue."""
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in SHAPE], indexing='ij')
    radius = (z**2 + y**2 + x**2).sqrt()
    fractions = torch.zeros(len(BRAINWEB_CLASSES), *SHAPE)
    shells = (
        ('wht', 0.0, 0.5),
        ('gry', 0.5, 0.65),
        ('csf', 0.65, 0.7),
        ('skl', 0.7, 0.8),
        ('fat', 0.8, 0.9),
    )  # typos: ignore
    for name, inner, outer in shells:
        fractions[BRAINWEB_CLASSES.index(name)] = ((radius >= inner) & (radius < outer)).float()
    return (fractions * 255).to(torch.uint8)[None].expand(batch_size, -1, -1, -1, -1)


def augmentation(**kwargs: Any) -> TissuePhantomAugmentation:
    """Create an augmentation with an output grid of half the input resolution."""
    kwargs.setdefault('shape', SpatialDimension(12, 14, 12))
    kwargs.setdefault('fov', SpatialDimension(SHAPE[0] * VOXEL, SHAPE[1] * VOXEL, SHAPE[2] * VOXEL))
    kwargs.setdefault('input_voxel_size', VOXEL)
    return TissuePhantomAugmentation(**kwargs)


def test_output() -> None:
    """Test shapes, bounds and devices of the phantom."""
    phantom = augmentation()(synthetic_head(), seed=0)
    assert phantom.fractions.shape == (2, 11, 12, 14, 12)
    assert phantom.m0.shape == (2, 11)
    assert phantom.b0.shape == (2, 12, 14, 12)
    assert phantom.b1.dtype == torch.complex64
    assert phantom.csm is not None
    assert phantom.csm.shape == (2, 8, 12, 14, 12)
    assert phantom.classnames == BRAINWEB_CLASSES
    assert phantom.fractions.min() >= 0
    assert phantom.fractions.sum(1).max() <= 1 + 1e-6
    assert phantom.fractions.sum(1).amax((-3, -2, -1)).min() > 0.9  # the head is inside the field of view
    assert phantom.draws is not None
    assert phantom.draws.seed.shape == (2,)
    assert torch.isfinite(phantom.b0).all()
    assert phantom.device == torch.device('cpu')


def test_identity() -> None:
    """Test that without augmentation the fractions are only downsampled."""
    augment = augmentation(affine=None, deformation=None)
    phantom = augment(synthetic_head(1), seed=0)
    expected = torch.nn.functional.avg_pool3d(synthetic_head(1).float() / 255, 2)
    torch.testing.assert_close(phantom.fractions, expected, atol=1e-5, rtol=0)


def test_reproducible() -> None:
    """Test that the same seed gives the same phantom and each sample only depends on its own seed."""
    augment = augmentation(lesions=LesionConfig(count=(1, 2)), b0=B0Config(susceptibility=True))
    first = augment(synthetic_head(), seed=1)
    second = augment(synthetic_head(), seed=1)
    torch.testing.assert_close(first.fractions, second.fractions)
    torch.testing.assert_close(first.b0, second.b0)
    assert first.draws is not None
    single = augment(synthetic_head(1), seed=first.draws.seed[1:])
    torch.testing.assert_close(single.fractions, first.fractions[1:], atol=1e-4, rtol=0)
    torch.testing.assert_close(single.b0, first.b0[1:], atol=1e-2, rtol=1e-4)
    torch.testing.assert_close(single.r1, first.r1[1:])
    other = augment(synthetic_head(), seed=2)
    assert not torch.equal(first.r1, other.r1)
    assert not torch.equal(first.fractions, other.fractions)


def test_independent_streams() -> None:
    """Test that changing one step does not change the draws of the others."""
    base = augmentation()(synthetic_head(), seed=3)
    changed = augmentation(affine=None, b1=None)(synthetic_head(), seed=3)
    torch.testing.assert_close(base.r1, changed.r1)
    torch.testing.assert_close(base.b0, changed.b0)
    torch.testing.assert_close(base.phase, changed.phase)
    assert base.draws is not None
    assert changed.draws is not None
    torch.testing.assert_close(base.draws.deformation_noise, changed.draws.deformation_noise)


def test_seed_errors() -> None:
    """Test the error for a wrong number of seeds."""
    with pytest.raises(ValueError, match='seeds'):
        augmentation()(synthetic_head(2), seed=[1, 2, 3])


def test_lesions() -> None:
    """Test that lesions replace white matter only."""
    augment = augmentation(lesions=LesionConfig(count=(3, 3), size=(0.01, 0.02)), affine=None, deformation=None)
    with_lesions = augment(synthetic_head(), seed=4)
    without = augmentation(affine=None, deformation=None)(synthetic_head(), seed=4)
    assert with_lesions.classnames[-1] == 'lesion'
    lesion = with_lesions.fractions[:, -1]
    assert (lesion.sum((-3, -2, -1)) > 0).all()
    wm = BRAINWEB_CLASSES.index('wht')  # typos: ignore
    torch.testing.assert_close(with_lesions.fractions[:, wm] + lesion, without.fractions[:, wm])
    torch.testing.assert_close(with_lesions.fractions.sum(1), without.fractions.sum(1))
    assert with_lesions.draws is not None
    assert with_lesions.draws.lesions.shape == (2, 3, 15)
    assert torch.isfinite(with_lesions.draws.lesions).all()


def test_lesions_need_white_matter() -> None:
    """Test the error if there is no white matter class."""
    with pytest.raises(ValueError, match='white matter'):
        augmentation(classnames=('gry',), lesions=LesionConfig())


def test_jacobian_floor() -> None:
    """Test that strong deformations are reduced until the Jacobian floor is met."""
    config = DeformationConfig(amplitude=0.05, correlation_length=0.02, jacobian_floor=0.5)
    phantom = augmentation(deformation=config)(synthetic_head(), seed=5)
    assert phantom.draws is not None
    scale = phantom.draws.deformation_scale
    assert (scale < config.amplitude).all()
    noise = phantom.draws.deformation_noise
    fine = torch.nn.functional.interpolate(noise, size=(12, 14, 12), mode='trilinear', align_corners=True)
    spacing = [f / n for f, n in zip((0.096, 0.112, 0.096), (12, 14, 12), strict=True)]
    determinant = _jacobian_determinant(fine * scale[:, None, None, None, None], spacing)
    assert determinant.min() >= config.jacobian_floor - 1e-6


def test_jacobian_floor_fallback() -> None:
    """Test that a deformation that still folds after ten halvings is removed, and the floor is checked."""
    config = DeformationConfig(amplitude=1e3, correlation_length=0.02, jacobian_floor=0.5)
    phantom = augmentation(deformation=config)(synthetic_head(), seed=5)
    assert phantom.draws is not None
    assert (phantom.draws.deformation_scale == 0).all()
    with pytest.raises(ValueError, match='at most 1'):
        DeformationConfig(jacobian_floor=1.5)


def test_centering() -> None:
    """Test that the tissue is centered in the output even without an affine transform."""
    corner = torch.zeros(1, len(BRAINWEB_CLASSES), *SHAPE, dtype=torch.uint8)
    corner[:, BRAINWEB_CLASSES.index('csf'), :4, :4, :4] = 255
    phantom = augmentation(shape=SpatialDimension(*SHAPE), affine=None, deformation=None)(corner, seed=0)
    total = phantom.fractions.sum(1)[0]
    center = [
        (total.sum(dims) * torch.arange(n)).sum() / total.sum()
        for dims, n in (((1, 2), SHAPE[0]), ((0, 2), SHAPE[1]), ((0, 1), SHAPE[2]))
    ]
    torch.testing.assert_close(torch.stack(center), (torch.tensor(SHAPE) - 1) / 2, atol=0.1, rtol=0)


def test_planar() -> None:
    """Test a single slice: in-plane augmentation only."""
    slab = synthetic_head()[:, :, SHAPE[0] // 2 : SHAPE[0] // 2 + 1]
    augment = augmentation(shape=SpatialDimension(1, 14, 12), fov=SpatialDimension(VOXEL, 0.112, 0.096))
    phantom = augment(slab, seed=6)
    assert phantom.fractions.shape == (2, 11, 1, 14, 12)
    assert phantom.fractions.sum(1).max() <= 1 + 1e-6
    assert phantom.fractions.sum(1).amax((-3, -2, -1)).min() > 0.9
    assert phantom.draws is not None
    assert (phantom.draws.deformation_noise[:, 0] == 0).all()
    with pytest.raises(ValueError, match='z = 1'):
        augmentation()(slab)
    with pytest.raises(ValueError, match='susceptibility'):
        augmentation(shape=SpatialDimension(1, 14, 12), b0=B0Config(susceptibility=True))


def test_affine_flip() -> None:
    """Test that a certain flip mirrors the phantom."""
    asymmetric = synthetic_head(1).clone()
    asymmetric[..., : SHAPE[2] // 2] = 0
    no_flip = augmentation(affine=None, deformation=None)(asymmetric, seed=7)
    config = AffineConfig(max_rotation=(0, 0, 0), max_shear=0, max_scaling=0, max_translation=0, p_flip=(0, 0, 1))
    flip = augmentation(affine=config, deformation=None)(asymmetric, seed=7)
    torch.testing.assert_close(flip.fractions, no_flip.fractions.flip(-1), atol=1e-5, rtol=0)


def test_susceptibility_sphere() -> None:
    """Test the field of a sphere against the analytic solution."""
    n, radius = 64, 0.2
    coordinates = torch.linspace(-1 + 1 / n, 1 - 1 / n, n)
    z, y, x = torch.meshgrid(coordinates, coordinates, coordinates, indexing='ij')
    sphere = ((z**2 + y**2 + x**2) < radius**2).double()
    delta_chi = 1e-6
    field = susceptibility_b0(sphere * delta_chi, SpatialDimension(2.0, 2.0, 2.0), 3.0)
    scale = delta_chi * GAMMA_BAR * 3.0
    center = n // 2
    inside = field[center - 2 : center + 2, center - 2 : center + 2, center - 2 : center + 2]
    assert inside.abs().max() < 0.05 * scale
    # outside, on the B0 axis: 2/3 delta_chi (a / r)^3
    index = center + 12
    r = coordinates[index].item()
    expected = 2 / 3 * scale * (radius / r) ** 3
    assert field[index, center, center].item() == pytest.approx(expected, rel=0.15)
    # outside, perpendicular to B0: -1/3 delta_chi (a / r)^3
    assert field[center, index, center].item() == pytest.approx(-expected / 2, rel=0.15)


def test_shim_removes_polynomial() -> None:
    """Test that shimming removes a second order polynomial."""
    shape = (8, 9, 10)
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, n, dtype=torch.float64) for n in shape], indexing='ij')
    polynomial = (3 + 2 * z - y + 0.5 * x * y + z**2)[None]
    mask = torch.ones(1, *shape, dtype=torch.bool)
    assert shim(polynomial, mask, order=2, stride=1).abs().max() < 1e-8
    assert shim(polynomial, mask, order=1, stride=1).abs().max() > 0.1


def test_susceptibility_in_phantom() -> None:
    """Test that the susceptibility field is added and shimmed inside the head."""
    without = augmentation(b0=B0Config(sigma_ppm=0))(synthetic_head(1), seed=8)
    with_field = augmentation(b0=B0Config(sigma_ppm=0, susceptibility=True))(synthetic_head(1), seed=8)
    assert without.b0.abs().max() == 0
    assert with_field.b0.abs().max() > 1
    assert with_field.b0.abs().max() < 1000


def test_field_strength() -> None:
    """Test that the field strength selects the tissue table and scales the chemical shift."""
    phantom = augmentation(field_strength=7.0)(synthetic_head(1), seed=9)
    fat = BRAINWEB_CLASSES.index('fat')
    assert phantom.chemical_shift[0, fat].item() == pytest.approx(-3.4e-6 * GAMMA_BAR * 7.0)
    with pytest.raises(ValueError, match='tissue table'):
        augmentation(field_strength=2.0)
    replaced = dataclasses.replace(augmentation(), field_strength=7.0)(synthetic_head(1), seed=9)
    torch.testing.assert_close(replaced.r1, phantom.r1)


def test_shim_thin_volume() -> None:
    """Test that shimming a volume with too few slices for the polynomial gives a finite field."""
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 8, dtype=torch.float64)] * 2, indexing='ij')
    field = (1 + y + x * y).expand(1, 2, 8, 8)  # the fit only sees one of the two slices
    shimmed = shim(field, torch.ones_like(field, dtype=torch.bool), order=2, stride=2)
    assert shimmed.abs().max() < 1e-8


@pytest.mark.cuda
def test_cuda() -> None:
    """Test that the phantom is created on the device of the fractions with the same values."""
    augment = augmentation(lesions=LesionConfig(count=(1, 1)))
    cpu = augment(synthetic_head(), seed=10)
    cuda = augment(synthetic_head().cuda(), seed=10)
    assert cuda.fractions.is_cuda
    assert cuda.device == torch.device('cuda', 0)
    assert cuda.csm is not None
    assert cuda.csm.is_cuda
    torch.testing.assert_close(cuda.fractions.cpu(), cpu.fractions, atol=1e-4, rtol=0)
    torch.testing.assert_close(cuda.r1.cpu(), cpu.r1)
