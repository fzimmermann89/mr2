"""Tests for the tissue property tables."""

import pytest
import torch
from mr2.phantoms.tissues import (
    BRAINWEB_TISSUES,
    FAT_CHEMICAL_SHIFT_PPM,
    GAMMA_BAR,
    Distribution,
    TissueProperties,
    sample_tissue_table,
)

CLASSES = ('skl', 'gry', 'wht', 'csf', 'mrw', 'dura', 'fat', 'fat2', 'mus', 'm-s', 'ves', 'lesion')  # typos: ignore


@pytest.mark.parametrize('field_strength', [1.5, 3.0, 7.0])
def test_tables_complete(field_strength: float) -> None:
    """Test that every class has every property with a source."""
    table = BRAINWEB_TISSUES[field_strength]
    assert set(table) == set(CLASSES)
    for properties in table.values():
        for key in ('m0', 't1', 't2', 't2star', 'adc'):
            distribution = getattr(properties, key)
            assert isinstance(distribution, Distribution)
            assert distribution.citation
    assert table['fat'].chemical_shift_ppm == FAT_CHEMICAL_SHIFT_PPM
    assert table['mrw'].chemical_shift_ppm == FAT_CHEMICAL_SHIFT_PPM
    assert table['wht'].chemical_shift_ppm == 0  # typos: ignore


def test_t1_increases_with_field() -> None:
    """Test that brain T1 increases with the field strength."""
    for name in ('gry', 'wht'):  # typos: ignore
        t1 = [BRAINWEB_TISSUES[b][name].t1.mean for b in (1.5, 3.0, 7.0)]
        assert t1 == sorted(t1)


def test_distribution_invalid() -> None:
    """Test that invalid distributions are rejected."""
    with pytest.raises(ValueError, match='mean'):
        Distribution(-1.0, None, 'x')
    with pytest.raises(ValueError, match='standard deviation'):
        Distribution(1.0, -0.1, 'x')
    with pytest.raises(ValueError, match='citation'):
        Distribution(1.0, 0.1, '')


def test_tissue_properties_zero_relaxation() -> None:
    """Test that zero relaxation times are rejected, but zero M0 and ADC are allowed."""
    zero, one = Distribution(0.0, None, 'x'), Distribution(1.0, None, 'x')
    TissueProperties(m0=zero, t1=one, t2=one, t2star=one, adc=zero)
    with pytest.raises(ValueError, match='t2'):
        TissueProperties(m0=one, t1=one, t2=zero, t2star=one, adc=one)


def test_distribution_log_normal() -> None:
    """Test that draws have the literature mean and standard deviation."""
    distribution = Distribution(2.0, 0.5, 'x')
    mu, sigma = distribution.log_normal_parameters()
    samples = torch.exp(
        mu + sigma * torch.randn(200_000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    )
    assert samples.mean().item() == pytest.approx(2.0, rel=0.01)
    assert samples.std().item() == pytest.approx(0.5, rel=0.02)
    assert Distribution(2.0, None, 'x').log_normal_parameters(default_cv=0.25)[1] == pytest.approx(sigma)


def test_sample_tissue_table() -> None:
    """Test shapes, constraints, and reproducibility of the drawn tissue table."""
    generators = [torch.Generator().manual_seed(i) for i in range(64)]
    table = sample_tissue_table(BRAINWEB_TISSUES[3.0], CLASSES, generators, 3.0, spread=3.0)
    for value in table.values():
        assert value.shape == (64, len(CLASSES))
        assert value.dtype == torch.float32
        assert torch.isfinite(value).all()
    assert (table['r2'] >= table['r1']).all()  # T2 <= T1
    assert (table['r2prime'] > 0).all()
    r2star = table['r2'] + table['r2prime']
    assert (table['r2'] / r2star <= 0.95 + 1e-6).all()  # T2* <= 0.95 T2
    fat = CLASSES.index('fat')
    torch.testing.assert_close(table['chemical_shift'][:, fat], torch.full((64,), -3.4e-6 * GAMMA_BAR * 3.0))
    assert (table['chemical_shift'][:, CLASSES.index('gry')] == 0).all()
    assert (table['m0'][:, CLASSES.index('skl')] == 0).all()
    again = sample_tissue_table(BRAINWEB_TISSUES[3.0], CLASSES, [torch.Generator().manual_seed(0)], 3.0, spread=3.0)
    torch.testing.assert_close(again['r1'][0], table['r1'][0])
    assert not torch.equal(table['r1'][0], table['r1'][1])


def test_sample_tissue_table_mean() -> None:
    """Test that spread 0 gives the literature means."""
    table = sample_tissue_table(BRAINWEB_TISSUES[7.0], ['wht'], [torch.Generator()], 7.0, spread=0.0)  # typos: ignore
    wm = BRAINWEB_TISSUES[7.0]['wht']  # typos: ignore
    assert table['r1'].item() == pytest.approx(1 / wm.t1.mean)
    assert table['r2'].item() == pytest.approx(1 / wm.t2.mean)
    assert table['r2'].item() + table['r2prime'].item() == pytest.approx(1 / wm.t2star.mean, rel=1e-5)


def test_sample_tissue_table_unknown_class() -> None:
    """Test the error for a class without properties."""
    with pytest.raises(KeyError, match='bone'):
        sample_tissue_table(BRAINWEB_TISSUES[3.0], ['bone'], [torch.Generator()], 3.0)
