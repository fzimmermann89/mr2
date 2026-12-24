"""Tests for absolute position encoding"""

import pytest
import torch
from mr2.nn import AbsolutePositionEncoding
from mr2.utils import RandomGenerator


@pytest.mark.parametrize(
    'device',
    [
        pytest.param('cpu', id='cpu'),
        pytest.param('cuda', marks=pytest.mark.cuda, id='cuda'),
    ],
)
def test_absolute_position_encodings(device: str) -> None:
    """Test absolute position encoding."""
    n_features = 32
    shape = (1, 2 * n_features, 32, 32)
    ape = AbsolutePositionEncoding(2, n_features, True, 128).to(device)
    rng = RandomGenerator(444)
    x1 = rng.float32_tensor(shape).to(device)
    x2 = rng.float32_tensor(shape).to(device)
    y1, y2 = ape(x1), ape(x2)
    assert y1.shape == x1.shape
    torch.testing.assert_close(y1 - x1, y2 - x2)
    assert (x1[:, n_features:] == y1[:, n_features:]).all()  # unembedded features


def test_absolute_position_encodings_3d() -> None:
    """Three coordinates, three pairwise radii, and the 3D radius are encoded."""
    encoding = AbsolutePositionEncoding(3, 28, include_radii=True, base_resolution=8).encoding[0]
    assert len(encoding.flatten(1).unique(dim=0)) == 28
    # Four features for each of the seven coordinates. The first ones only depend on x.
    torch.testing.assert_close(encoding[:4], encoding[:4, :1, :1, :].expand_as(encoding[:4]))
