"""Tests for Wavelet Operator."""

from collections.abc import Sequence
from typing import cast, get_args

import numpy as np
import pytest
import torch
from mr2.operators import WaveletOp
from mr2.operators.WaveletOp import WaveletType
from mr2.utils import RandomGenerator
from mr2.utils.reshape import normalize_indices
from ptwt.conv_transform import wavedec
from ptwt.conv_transform_2 import wavedec2
from ptwt.conv_transform_3 import wavedec3
from pywt import wavelist

from tests import (
    dotproduct_adjointness_test,
    forward_mode_autodiff_of_linear_operator_test,
    gradient_of_linear_operator_test,
    linear_operator_unitary_test,
    operator_isometry_test,
)


def create_wavelet_op_and_domain_range(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> tuple[WaveletOp, torch.Tensor, torch.Tensor]:
    """Create a wavelet operator and an element from domain and range."""
    rng = RandomGenerator(seed=0)

    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name=wavelet_name)

    # calculate 1D length of wavelet coefficients
    wavelet_stack_length = torch.sum(torch.as_tensor([(np.prod(shape)) for shape in wavelet_op.coefficients_shape]))

    # sorted and normed dimensions needed to correctly calculate range
    dim_sorted = sorted(normalize_indices(len(img_shape), dim), reverse=True)
    range_shape = list(img_shape)
    range_shape[dim_sorted[-1]] = int(wavelet_stack_length)
    [range_shape.pop(d) for d in dim_sorted[:-1]]

    u = rng.complex64_tensor(size=img_shape)
    v = rng.complex64_tensor(size=range_shape)
    return wavelet_op, u, v


@pytest.mark.parametrize(
    ('img_shape', 'domain_shape', 'dim'),
    [
        ((5, 16, 16, 16), (16,), (-1,)),
        ((5, 16, 16, 16), (16, 16), (-2, -1)),
        ((5, 16, 16, 16), (16, 16, 16), (-3, -2, -1)),
    ],
)
def test_wavelet_op_coefficient_transform(
    img_shape: Sequence[int], domain_shape: Sequence[int], dim: tuple[int] | tuple[int, int] | tuple[int, int, int]
) -> None:
    """Test transform between ptwt and mr2 coefficient format."""
    rng = RandomGenerator(seed=0)
    img = rng.float32_tensor(size=img_shape)
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim)
    if len(dim) == 1:
        coeff_ptwt = wavedec(img, 'haar', level=2, mode='reflect')
        coeff_mr2 = wavelet_op._format_coeffs_1d(coeff_ptwt)
        coeff_ptwt_transformed_1d = wavelet_op._undo_format_coeffs_1d(coeff_mr2)

        # all entries are single tensors
        for i in range(len(coeff_ptwt_transformed_1d)):
            assert torch.allclose(coeff_ptwt[i], coeff_ptwt_transformed_1d[i])

    elif len(dim) == 2:
        coeff_ptwt = wavedec2(img, 'haar', level=2, mode='reflect')
        coeff_mr2 = wavelet_op._format_coeffs_2d(coeff_ptwt)
        coeff_ptwt_transformed_2d = wavelet_op._undo_format_coeffs_2d(coeff_mr2)

        # first entry is tensor, the rest is list of tensors
        assert torch.allclose(coeff_ptwt[0], coeff_ptwt_transformed_2d[0])  # type: ignore[arg-type]
        for i in range(1, len(coeff_ptwt_transformed_2d)):
            assert all(
                torch.allclose(coeff_ptwt[i][j], coeff_ptwt_transformed_2d[i][j]) for j in range(len(coeff_ptwt[i]))
            )

    elif len(dim) == 3:
        coeff_ptwt = wavedec3(img, 'haar', level=2, mode='reflect')
        coeff_mr2 = wavelet_op._format_coeffs_3d(coeff_ptwt)
        coeff_ptwt_transformed_3d = wavelet_op._undo_format_coeffs_3d(coeff_mr2)

        # first entry is tensor, the rest is dict
        assert torch.allclose(coeff_ptwt[0], coeff_ptwt_transformed_3d[0])  # type: ignore[arg-type]
        for i in range(1, len(coeff_ptwt_transformed_3d)):
            assert all(torch.allclose(coeff_ptwt[i][key], coeff_ptwt_transformed_3d[i][key]) for key in coeff_ptwt[i])


def test_wavelet_op_wrong_dim() -> None:
    """Wavelet only works for 1D, 2D and 3D data."""
    with pytest.raises(ValueError, match='Only 1D, 2D and 3D wavelet'):
        WaveletOp(dim=(0, 1, 2, 3))  # type: ignore[arg-type]


def test_wavelet_op_mismatch_dim_domain_shape() -> None:
    """Dimensions and shapes need to be of same length."""
    with pytest.raises(ValueError, match='Number of dimensions along which'):
        WaveletOp(domain_shape=(10, 20), dim=(-2,))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('dim', [(-1,), (-2, -1), (-3, -2, -1)])
def test_wavelet_op_input_shape_mismatch(dim: tuple, device: str) -> None:
    """Configured coefficient shapes require matching input dimensions."""
    op = WaveletOp((16,) * len(dim), dim=dim, wavelet_name='db4')
    shape = (16,) * (len(dim) - 1) + (12,)
    with pytest.raises(ValueError, match='domain_shape'):
        op(torch.ones(shape, device=device))


def test_wavelet_op_error_for_odd_domain_shape() -> None:
    with pytest.raises(NotImplementedError, match='ptwt only supports wavelet transforms for tensors with even'):
        WaveletOp(domain_shape=(11, 20), dim=(-2, -1))


def test_wavelet_op_complex_real_shape() -> None:
    """Test that the shape of the output tensors is the same for complex/real data."""
    img_shape = (16, 10, 20, 30)
    domain_shape = (20, 30, 16)
    dim = (-2, -1, -4)
    rng = RandomGenerator(seed=0)
    img_complex = rng.complex64_tensor(size=img_shape)
    img_real = rng.float32_tensor(size=img_shape)
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name='db4', level=None)
    (coeff_complex,) = wavelet_op(img_complex)
    (coeff_real,) = wavelet_op(img_real)
    assert coeff_complex.shape == coeff_real.shape
    assert wavelet_op.adjoint(coeff_complex)[0].shape == wavelet_op.adjoint(coeff_real)[0].shape


SHAPE_PARAMETERS = pytest.mark.parametrize(
    ('img_shape', 'domain_shape', 'dim'),
    [
        ((1, 5, 20, 30), (30,), (-1,)),
        ((5, 1, 16, 20, 30), (16,), (-3,)),
        ((1, 5, 20, 30), (20, 30), (-2, -1)),
        ((4, 10, 20, 30), (20, 30), (-2, -1)),
        ((4, 16, 20, 30), (16, 30), (-3, -1)),
        ((5, 16, 20, 30), (16, 20, 30), (-3, -2, -1)),
        ((16, 10, 20, 30), (16, 20, 30), (-4, -2, -1)),
        ((16, 10, 20, 30), (20, 30, 16), (-2, -1, -4)),
        ((16, 10, 20, 30), (20, 30, 16), (2, 3, 0)),
    ],
)


@pytest.mark.parametrize('wavelet_name', ['haar', 'db4'])
@SHAPE_PARAMETERS
def test_wavelet_op_isometry(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> None:
    """Test that the wavelet operator is a linear isometry."""
    rng = RandomGenerator(seed=0)
    img = rng.complex64_tensor(size=img_shape)
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name=wavelet_name, level=None)
    operator_isometry_test(wavelet_op, img)


@pytest.mark.parametrize('wavelet_name', ['haar', 'db4'])
@SHAPE_PARAMETERS
def test_wavelet_op_adjointness(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> None:
    """Test adjoint property; i.e. <Fu,v> == <u, F^Hv> for all u,v."""
    dotproduct_adjointness_test(*create_wavelet_op_and_domain_range(img_shape, domain_shape, dim, wavelet_name))


@pytest.mark.parametrize('wavelet_name', ['haar', 'db4'])
@SHAPE_PARAMETERS
def test_wavelet_op_unitary(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> None:
    """Test if wavelet operator is unitary."""
    rng = RandomGenerator(seed=0)
    img = rng.complex64_tensor(size=img_shape)
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name=wavelet_name)
    linear_operator_unitary_test(wavelet_op, img)


@pytest.mark.parametrize('wavelet_name', ['haar', 'db4'])
@SHAPE_PARAMETERS
def test_wavelet_op_grad(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> None:
    """Test gradient of wavelet operator."""
    gradient_of_linear_operator_test(*create_wavelet_op_and_domain_range(img_shape, domain_shape, dim, wavelet_name))


@pytest.mark.parametrize('wavelet_name', ['haar', 'db4'])
@SHAPE_PARAMETERS
def test_wavelet_op_forward_mode_autodiff(
    img_shape: Sequence[int],
    domain_shape: Sequence[int],
    dim: tuple[int] | tuple[int, int] | tuple[int, int, int],
    wavelet_name: WaveletType,
) -> None:
    """Test forward-mode autodiff of wavelet operator."""
    forward_mode_autodiff_of_linear_operator_test(
        *create_wavelet_op_and_domain_range(img_shape, domain_shape, dim, wavelet_name)
    )


@pytest.mark.cuda
def test_wavelet_op_cuda() -> None:
    """Test Wavelet operator works on CUDA devices."""

    img_shape = (16, 10, 20, 30)
    domain_shape = (20, 30, 16)
    dim = (-2, -1, -4)
    random_generator = RandomGenerator(seed=0)
    img_tensor = random_generator.complex64_tensor(size=img_shape)

    # Create on CPU, run on CPU
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name='db4', level=None)
    operator = wavelet_op.H @ wavelet_op
    (coeff,) = operator(img_tensor)
    assert coeff.is_cpu

    # Transfer to GPU, run on GPU
    wavelet_op = WaveletOp(domain_shape=domain_shape, dim=dim, wavelet_name='db4', level=None)
    operator = wavelet_op.H @ wavelet_op
    operator.cuda()
    (coeff,) = operator(img_tensor.cuda())
    assert coeff.is_cuda


@pytest.mark.parametrize('dim', [(-1,), (-2, -1), (-3, -2, -1), (1, 0)])
@pytest.mark.parametrize('batch_shape', [(), (1,), (2, 1, 3)])
@pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
@pytest.mark.parametrize('level', [0, 1])
def test_batch_shape_preserved(dim: tuple, batch_shape: tuple, dtype: torch.dtype, level: int) -> None:
    """Batch axes are independent and restored, including absent and singleton axes."""
    generator = torch.Generator().manual_seed(0)
    spatial_shape = (8,) * len(dim)
    image = torch.randn((*batch_shape, *spatial_shape), dtype=dtype, generator=generator)
    axes = normalize_indices(image.ndim, dim)
    image = image.moveaxis(tuple(range(-len(dim), 0)), axes)
    operator = WaveletOp(spatial_shape, dim, wavelet_name='haar', level=level)
    (coefficients,) = operator(image)
    torch.testing.assert_close(operator.H(coefficients)[0], image)

    # Compare with independent transforms, so flattening cannot mix batch entries.
    reference_dim = (-1,) if len(dim) == 1 else (-2, -1) if len(dim) == 2 else (-3, -2, -1)
    reference_operator = WaveletOp(spatial_shape, reference_dim, wavelet_name='haar', level=level)
    samples = image.moveaxis(axes, tuple(range(-len(dim), 0))).reshape(-1, *spatial_shape)
    expected = torch.stack([reference_operator(sample)[0] for sample in samples])
    expected = expected.reshape(*batch_shape, expected.shape[-1]).moveaxis(-1, min(axes))
    torch.testing.assert_close(coefficients, expected)
    dual = torch.randn(coefficients.shape, dtype=dtype, generator=generator)
    torch.testing.assert_close(
        (coefficients.conj() * dual).sum(),
        (image.conj() * operator.H(dual)[0]).sum(),
    )


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('wavelet_name', ['bior2.2', 'rbio2.2'])
def test_wavelet_op_biorthogonal_adjoint(wavelet_name: WaveletType, device: str) -> None:
    """Biorthogonal reconstruction must not be presented as the linear adjoint."""
    op = WaveletOp((16,), dim=(-1,), wavelet_name=wavelet_name, level=1)
    coefficients = op(torch.ones(16, device=device))[0]
    with pytest.raises(NotImplementedError, match='Biorthogonal'):
        op.H(coefficients)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('wavelet_name', ['bior2.2', 'rbio2.2'])
@pytest.mark.parametrize('dim', [(-1,), (-2, -1), (-3, -2, -1)])
def test_wavelet_op_biorthogonal_level_zero(wavelet_name: WaveletType, dim: tuple, device: str) -> None:
    """At explicit level zero no filters are applied, so the adjoint is the identity."""
    shape = (8,) * len(dim)
    op = WaveletOp(shape, dim=dim, wavelet_name=wavelet_name, level=0)
    rng = RandomGenerator(seed=0)
    image = rng.complex64_tensor(shape).to(device)
    dual = rng.complex64_tensor((image.numel(),)).to(device)
    torch.testing.assert_close(op(image)[0], image.flatten())
    torch.testing.assert_close(op.H(dual)[0], dual.reshape(shape))
    dotproduct_adjointness_test(op, image, dual)


def test_wavelet_types_are_discrete() -> None:
    """Every advertised wavelet is supported by a discrete wavelet transform."""
    assert set(get_args(WaveletType)) <= set(wavelist(kind='discrete'))


@pytest.mark.parametrize('domain_shape', [None, (16, 16)])
@pytest.mark.parametrize('wavelet_name', ['gaus1', 'mexh', 'morl', 'cgau1', 'shan', 'fbsp', 'cmor'])  # typos: ignore
def test_wavelet_op_continuous_wavelets(domain_shape: tuple[int, int] | None, wavelet_name: str) -> None:
    """Continuous wavelets fail at construction even with a deferred domain."""
    with pytest.raises(ValueError, match='wavelet'):
        WaveletOp(domain_shape, wavelet_name=cast(WaveletType, wavelet_name))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('dim', [(-1,), (-2, -1), (-3, -2, -1)])
def test_wavelet_op_domain_too_small(dim: tuple, device: str) -> None:
    """Automatic levels must not silently replace the transform with the identity."""
    domain_shape = (16, 16, 12)[-len(dim) :]
    with pytest.raises(ValueError, match='too small'):
        WaveletOp(domain_shape, dim, wavelet_name='db4')
    op = WaveletOp(dim=dim, wavelet_name='db4')
    with pytest.raises(ValueError, match='too small'):
        op(torch.ones(domain_shape, device=device))

    # An explicitly requested level zero remains a supported identity transform.
    image = torch.ones(domain_shape, device=device)
    op = WaveletOp(domain_shape, dim, wavelet_name='db4', level=0)
    torch.testing.assert_close(op(image)[0], image.flatten())
    torch.testing.assert_close(op.H(op(image)[0])[0], image)


@pytest.mark.parametrize('wavelet_name', ['haar', 'db2', 'dmey'])
def test_wavelet_op_gram(wavelet_name: WaveletType) -> None:
    """The gram matches applying the operator and its adjoint, also for only approximately orthogonal wavelets."""
    operator = WaveletOp((256,), (-1,), wavelet_name=wavelet_name, level=1)
    image = RandomGenerator(0).float64_tensor((4, 256))
    torch.testing.assert_close(operator.gram(image), (operator.H @ operator)(image))
