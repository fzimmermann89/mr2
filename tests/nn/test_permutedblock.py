"""Tests for PermutedBlock module."""

import pytest
import torch
from mr2.nn import ComplexAsChannel, FiLM, PermutedBlock
from mr2.utils import RandomGenerator


@pytest.mark.parametrize('cond_batch', [1, 2])
@pytest.mark.parametrize(
    'device',
    [
        pytest.param('cpu', id='cpu'),
        pytest.param('cuda', id='cuda', marks=pytest.mark.cuda),
    ],
)
@pytest.mark.parametrize(
    ('features_last', 'input_shape', 'apply_along_dim'),
    [
        (False, (2, 4, 3, 5), (-1,)),
        (True, (2, 3, 5, 4), (-2,)),
    ],
)
def test_permutedblock_conditioning(
    features_last: bool, input_shape: tuple[int, ...], apply_along_dim: tuple[int, ...], device: str, cond_batch: int
) -> None:
    """Folding spatial slices into the batch preserves conditioning and gradients."""
    rng = RandomGenerator(seed=42)
    x = rng.float32_tensor(input_shape).to(device)
    cond = rng.float32_tensor((cond_batch, 8)).to(device).requires_grad_(True)
    film = FiLM(channels=4, cond_dim=8, features_last=features_last).to(device)
    block = PermutedBlock(apply_along_dim, film, features_dim=-1 if features_last else 1)

    output = block(x, cond=cond)
    expected = film(x, cond=cond)
    torch.testing.assert_close(output, expected)

    expected_grad = torch.autograd.grad(expected.square().mean(), cond)[0]
    output.square().mean().backward()
    assert cond.grad is not None, 'No gradient computed for conditioning'
    torch.testing.assert_close(cond.grad, expected_grad)
    assert torch.isfinite(cond.grad).all(), 'Non-finite conditioning gradients'
    assert cond.grad.abs().max() > 0, 'Conditioning gradients are zero'


def test_permutedblock_image_layout() -> None:
    """Apply a network along time, y, and x of complex images with separate batch, coils, and z dimensions."""
    x = RandomGenerator(seed=42).complex64_tensor((2, 5, 1, 3, 8, 7))
    conv = torch.nn.Conv3d(2, 2, 3, padding=1)
    output = PermutedBlock((1, -2, -1), ComplexAsChannel(conv), features_dim=-4)(x)
    for z in range(3):
        expected = ComplexAsChannel(conv)(x[:, :, :, z].movedim(2, 1)).movedim(1, 2)
        torch.testing.assert_close(output[:, :, :, z], expected)

    # without batch dimension
    conv2d = torch.nn.Conv2d(5, 5, 3, padding=1)
    image = x[0, :, 0].real
    torch.testing.assert_close(
        PermutedBlock((-2, -1), conv2d, features_dim=-4)(image), conv2d(image.movedim(1, 0)).movedim(0, 1)
    )

    linear = torch.nn.Linear(7, 3)
    for features_dim in (-1, 3):
        torch.testing.assert_close(
            PermutedBlock((2,), linear, features_dim)(x[:, 0].real[..., 0, :, :]), linear(x[:, 0].real[..., 0, :, :])
        )
