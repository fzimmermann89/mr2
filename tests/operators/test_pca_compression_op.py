"""Tests for PCA Compression Operator."""

from collections.abc import Sequence

import pytest
import torch
from mr2.operators import PCACompressionOp
from mr2.utils import RandomGenerator

from tests import (
    dotproduct_adjointness_test,
    forward_mode_autodiff_of_linear_operator_test,
    gradient_of_linear_operator_test,
)


def create_pca_compression_op_and_domain_range(
    init_data_shape: Sequence[int], input_shape: Sequence[int], n_components: int
) -> tuple[PCACompressionOp, torch.Tensor, torch.Tensor]:
    """Create a pca compression operator and an element from domain and range."""
    # Create test data
    rng = RandomGenerator(seed=0)
    data_to_calculate_compression_matrix_from = rng.complex64_tensor(init_data_shape)
    u = rng.complex64_tensor(input_shape)
    output_shape = (*input_shape[:-1], n_components)
    v = rng.complex64_tensor(output_shape)

    # Create operator and apply
    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from, n_components=n_components)
    return pca_comp_op, u, v


SHAPE_PARAMETERS = pytest.mark.parametrize(
    ('init_data_shape', 'input_shape', 'n_components'),
    [
        ((40, 10), (100, 10), 6),
        ((40, 10), (3, 4, 5, 100, 10), 3),
        ((3, 4, 40, 10), (3, 4, 100, 10), 6),
        ((3, 4, 40, 10), (7, 3, 4, 100, 10), 3),
    ],
)


@SHAPE_PARAMETERS
def test_pca_compression_op_adjoint(
    init_data_shape: Sequence[int], input_shape: Sequence[int], n_components: int
) -> None:
    """Test adjointness of PCA Compression Op."""
    dotproduct_adjointness_test(*create_pca_compression_op_and_domain_range(init_data_shape, input_shape, n_components))


@SHAPE_PARAMETERS
def test_pca_compression_op_grad(init_data_shape: Sequence[int], input_shape: Sequence[int], n_components: int) -> None:
    """Test gradient of PCA Compression Op."""
    gradient_of_linear_operator_test(
        *create_pca_compression_op_and_domain_range(init_data_shape, input_shape, n_components)
    )


@SHAPE_PARAMETERS
def test_pca_compression_op_forward_mode_autodiff(
    init_data_shape: Sequence[int], input_shape: Sequence[int], n_components: int
) -> None:
    """Test forward-mode autodiff of PCA Compression Op."""
    forward_mode_autodiff_of_linear_operator_test(
        *create_pca_compression_op_and_domain_range(init_data_shape, input_shape, n_components)
    )


@pytest.mark.parametrize(('init_data_shape', 'input_shape'), [((10, 6), (100, 3)), ((2, 10, 6), (3, 20, 6))])
def test_pca_compression_op_wrong_shapes(init_data_shape: Sequence[int], input_shape: Sequence[int]) -> None:
    """Test if Operator raises error if shape mismatch."""
    # Create test data
    rng = RandomGenerator(seed=0)
    data_to_calculate_compression_matrix_from = rng.complex64_tensor(init_data_shape)
    input_data = rng.complex64_tensor(input_shape)

    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from, n_components=2)

    with pytest.raises(RuntimeError, match='Matrix'):
        pca_comp_op(input_data)

    with pytest.raises(RuntimeError, match=r'Matrix\^H'):
        pca_comp_op.adjoint(input_data)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('batch_shape', [(), (1,), (1, 4)])
@pytest.mark.parametrize('adjoint', [False, True])
def test_pca_compression_op_unexpanded_batch(batch_shape: tuple[int, ...], adjoint: bool, device: str) -> None:
    """Inputs must include all batch entries needed by the compression matrices."""
    rng = RandomGenerator(seed=0)
    op = PCACompressionOp(rng.complex64_tensor((2, 20, 5)), 3).to(device)
    data = rng.complex64_tensor((*batch_shape, 3 if adjoint else 5)).to(device)
    with pytest.raises(ValueError, match='fully expanded batch dimensions'):
        (op.H if adjoint else op)(data)


@pytest.mark.parametrize('adjoint', [False, True])
def test_pca_compression_op_checks_before_matmul(adjoint: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid batch expansion must fail before allocating the matrix product."""
    op = PCACompressionOp(torch.randn(2, 20, 5), 3)
    data = torch.ones(3 if adjoint else 5)

    def unexpected_matmul(*args: torch.Tensor) -> torch.Tensor:
        raise AssertionError('Invalid input reached matrix multiplication.')

    monkeypatch.setattr(torch.Tensor, '__matmul__', unexpected_matmul)
    with pytest.raises(ValueError, match='fully expanded batch dimensions'):
        (op.H if adjoint else op)(data)


def test_pca_compression_op_with_varimax_rotation() -> None:
    """Test PCA compression with Varimax rotation preserves the PCA subspace."""
    rng = RandomGenerator(seed=0)
    data = rng.complex64_tensor((40, 10))
    pca_comp_op = PCACompressionOp(data=data, n_components=6)
    rotated_pca_comp_op = PCACompressionOp(data=data, n_components=6, rotate=True)

    assert rotated_pca_comp_op._compression_matrix.shape == pca_comp_op._compression_matrix.shape
    torch.testing.assert_close(
        rotated_pca_comp_op._compression_matrix @ rotated_pca_comp_op._compression_matrix.mH,
        pca_comp_op._compression_matrix @ pca_comp_op._compression_matrix.mH,
    )
    torch.testing.assert_close(
        rotated_pca_comp_op._compression_matrix.mH @ rotated_pca_comp_op._compression_matrix,
        pca_comp_op._compression_matrix.mH @ pca_comp_op._compression_matrix,
    )


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64])
@pytest.mark.parametrize('centering', [False, True])
def test_pca_compression_op_rank_one_reconstruction(device: str, dtype: torch.dtype, centering: bool) -> None:
    """One principal component reconstructs rank-one data with arbitrary coil phases."""
    rng = RandomGenerator(seed=0)
    weights = rng.randn_tensor((2, 6), dtype, device=device)
    signal = torch.tensor([1, 2, -1, -2], dtype=dtype, device=device)
    data = signal[:, None] * weights[:, None, :]
    operator = PCACompressionOp(data, n_components=1, centering=centering)

    (reconstructed,) = (operator.H @ operator)(data)

    torch.testing.assert_close(reconstructed, data, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64])
@pytest.mark.parametrize('centering', [False, True])
@pytest.mark.parametrize('rotate', [False, True])
@pytest.mark.parametrize('n_components', [1, 3])
def test_pca_compression_op_captured_energy(
    device: str, dtype: torch.dtype, centering: bool, rotate: bool, n_components: int
) -> None:
    """PCA retains the same energy as the optimal truncated SVD, including after rotation."""
    rng = RandomGenerator(seed=0)
    data = rng.randn_tensor((2, 40, 6), dtype, device=device) @ rng.randn_tensor((2, 6, 6), dtype, device=device)
    operator = PCACompressionOp(data, n_components=n_components, centering=centering, rotate=rotate)
    if centering:
        data = data - data.mean(-2, keepdim=True)

    (compressed,) = operator(data)
    captured_energy = compressed.abs().square().sum(dim=(-2, -1))
    optimal_energy = torch.linalg.svdvals(data)[..., :n_components].square().sum(-1)

    torch.testing.assert_close(captured_energy, optimal_energy, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
def test_pca_compression_op_repeated_batched_complex_cuda() -> None:
    """Repeated batched PCA of complex data on CUDA is correct. Fails with `torch.linalg.eigh` in CUDA 12.6."""
    rng = RandomGenerator(seed=0)
    data = rng.complex64_tensor((16, 100, 6)).cuda() @ rng.complex64_tensor((16, 6, 32)).cuda()
    for _ in range(5):  # the first calls can be correct
        operator = PCACompressionOp(data, n_components=6)
        (reconstructed,) = (operator.H @ operator)(data)
        torch.testing.assert_close(reconstructed, data, atol=1e-3, rtol=1e-3)


@pytest.mark.cuda
def test_pca_compression_op_cuda() -> None:
    """Test if PCA compression operator works on CUDA devices."""
    init_data_shape = (40, 10)
    n_components = 6

    # Create test data
    generator = RandomGenerator(seed=0)
    data_to_calculate_compression_matrix_from = generator.complex64_tensor(init_data_shape)

    # Create on CPU, transfer to GPU, run on GPU
    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from, n_components=n_components)
    operator = pca_comp_op.H @ pca_comp_op
    operator.cuda()
    (comp_result,) = operator(data_to_calculate_compression_matrix_from.cuda())
    assert comp_result.is_cuda

    # Create on CPU, run on CPU
    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from, n_components=n_components)
    operator = pca_comp_op.H @ pca_comp_op
    (comp_result,) = operator(data_to_calculate_compression_matrix_from)
    assert comp_result.is_cpu

    # Create on GPU, run on GPU
    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from.cuda(), n_components=n_components)
    operator = pca_comp_op.H @ pca_comp_op
    (comp_result,) = operator(data_to_calculate_compression_matrix_from.cuda())
    assert comp_result.is_cuda

    # Create on GPU, transfer to CPU, run on CPU
    pca_comp_op = PCACompressionOp(data=data_to_calculate_compression_matrix_from.cuda(), n_components=n_components)
    operator = pca_comp_op.H @ pca_comp_op
    operator.cpu()
    (comp_result,) = operator(data_to_calculate_compression_matrix_from)
    assert comp_result.is_cpu
