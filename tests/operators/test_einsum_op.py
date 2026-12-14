"""Tests for Einsum Operator."""

from collections.abc import Sequence
from unittest.mock import patch

import pytest
import torch
from einops import einsum
from mr2.operators.EinsumOp import EinsumOp
from mr2.utils import RandomGenerator

from tests import (
    dotproduct_adjointness_test,
    forward_mode_autodiff_of_linear_operator_test,
    gradient_of_linear_operator_test,
)


def create_einsum_op_and_range_domain(
    tensor_shape: Sequence[int], input_shape: Sequence[int], rule: str, output_shape: Sequence[int], dtype: torch.dtype
) -> tuple[EinsumOp, torch.Tensor, torch.Tensor]:
    """Create an Einsum operator and an element from range and domain."""
    rng = RandomGenerator(seed=0)
    tensor = rng.rand_tensor(size=tensor_shape, dtype=dtype)
    u = rng.rand_tensor(size=input_shape, dtype=dtype)
    v = rng.rand_tensor(size=output_shape, dtype=dtype)
    einsum_op = EinsumOp(tensor, rule)
    return einsum_op, u, v


EINSUM_PARAMETERS = pytest.mark.parametrize(
    ('tensor_shape', 'input_shape', 'rule', 'output_shape'),
    [
        ((3, 3), (3), 'i j,j->i', (3)),  # matrix vector product
        ((2, 4), (2, 4), '... i, ... i->... i', (2, 4)),  # hadamard product
        ((2, 4, 3), (2, 3), '... i j, ... j->... i', (2, 4)),  # batched matrix product
        ((4, 3), (3, 2), '... i j , j k -> i k', (4, 2)),  # additional spaces in rule
        ((3, 5, 4, 2), (3, 2, 5), 'l ... i j, l j k -> k i l', (5, 4, 3)),  # general tensor contraction
    ],
)


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex128], ids=['float32', 'complex128'])
@EINSUM_PARAMETERS
def test_einsum_op(
    tensor_shape: Sequence[int], input_shape: Sequence[int], rule: str, output_shape: Sequence[int], dtype: torch.dtype
) -> None:
    """Test adjointness and shape."""
    dotproduct_adjointness_test(
        *create_einsum_op_and_range_domain(tensor_shape, input_shape, rule, output_shape, dtype)
    )


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex128], ids=['float32', 'complex128'])
@EINSUM_PARAMETERS
def test_einsum_op_grad(
    tensor_shape: Sequence[int], input_shape: Sequence[int], rule: str, output_shape: Sequence[int], dtype: torch.dtype
) -> None:
    """Test the gradient of the einsum operator."""
    gradient_of_linear_operator_test(
        *create_einsum_op_and_range_domain(tensor_shape, input_shape, rule, output_shape, dtype)
    )


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex128], ids=['float32', 'complex128'])
@EINSUM_PARAMETERS
def test_einsum_op_forward_mode_autodiff(
    tensor_shape: Sequence[int], input_shape: Sequence[int], rule: str, output_shape: Sequence[int], dtype: torch.dtype
) -> None:
    """Test forward-mode autodiff of the einsum operator."""
    forward_mode_autodiff_of_linear_operator_test(
        *create_einsum_op_and_range_domain(tensor_shape, input_shape, rule, output_shape, dtype)
    )


@pytest.mark.parametrize(
    ('matrix_dtype', 'input_dtype', 'expected_dtype'),
    [
        (torch.float32, torch.complex64, torch.complex64),
        (torch.complex64, torch.float32, torch.complex64),
        (torch.float64, torch.complex64, torch.complex128),
    ],
)
def test_einsum_op_mixed_dtypes(
    matrix_dtype: torch.dtype, input_dtype: torch.dtype, expected_dtype: torch.dtype
) -> None:
    """Forward and adjoint match matrix products in the promoted dtype."""
    rng = RandomGenerator(seed=0)
    matrix = rng.rand_tensor(size=(4, 3), dtype=matrix_dtype)
    x = rng.rand_tensor(size=(3,), dtype=input_dtype)
    y = rng.rand_tensor(size=(4,), dtype=input_dtype)
    op = EinsumOp(matrix)

    torch.testing.assert_close(op(x)[0], matrix.to(expected_dtype) @ x.to(expected_dtype))
    torch.testing.assert_close(op.H(y)[0], matrix.to(expected_dtype).mH @ y.to(expected_dtype))
    assert op.matrix.dtype == matrix_dtype


def test_einsum_op_outer_product() -> None:
    """Only the adjoint of an outer product contracts a shared index."""
    rng = RandomGenerator(seed=0)
    matrix = rng.float32_tensor(size=(4,))
    x = rng.complex64_tensor(size=(3,))
    op = EinsumOp(matrix, 'row, col -> row col')
    with patch('mr2.operators.EinsumOp.einsum', wraps=einsum) as contraction:
        (y,) = op(x)
        assert contraction.call_args.args[0] is matrix
    torch.testing.assert_close(y, matrix[:, None] * x)
    torch.testing.assert_close(op.H(y)[0], matrix.to(y.dtype) @ y)


def test_einsum_op_autocast() -> None:
    """Autocast can handle mixed real operands directly."""
    matrix = torch.ones(4, 3, dtype=torch.bfloat16)
    x = torch.ones(3)
    op = EinsumOp(matrix)
    with torch.autocast('cpu'), patch('mr2.operators.EinsumOp.einsum', wraps=einsum) as contraction:
        (y,) = op(x)
        assert contraction.call_args.args[0] is matrix
        torch.testing.assert_close(y, matrix @ x)


def test_einsum_op_real_matrix_complex_vectors() -> None:
    """A real matrix acts as a complex-linear operator on complex vectors."""
    rng = RandomGenerator(seed=0)
    op = EinsumOp(rng.float32_tensor(size=(4, 3)))
    x = rng.complex64_tensor(size=(5, 3))
    y = rng.complex64_tensor(size=(5, 4))
    dotproduct_adjointness_test(op, x, y)
    gradient_of_linear_operator_test(op, x, y)


@pytest.mark.parametrize(
    'rule',
    [
        'no -> coma',  # missing comma
        'no, arow',  # missing arrow
        ',no->first',  # missing first argument
        'no->second',  # missing second argument
        '',  # empty string
    ],
)
def test_einsum_op_invalid(rule: str) -> None:
    """Test with different invalid rules."""
    with pytest.raises(ValueError, match='pattern should match'):
        EinsumOp(torch.tensor([]), rule)


@pytest.mark.cuda
def test_einsum_op_cuda() -> None:
    """Test einsum operator works on cuda devices."""
    tensor_shape = (3, 5, 4, 2)
    input_shape = (3, 2, 5)
    rule = 'l ... i j, l j k -> k i l'
    generator = RandomGenerator(seed=0)
    generate_tensor = generator.complex128_tensor
    tensor = generate_tensor(size=tensor_shape)
    input_tensor = generate_tensor(size=input_shape)

    # Create on CPU, transfer to GPU, run on GPU
    einsum_op = EinsumOp(tensor, rule)
    operator = einsum_op.H @ einsum_op
    operator.cuda()
    (output_tensor,) = operator(input_tensor.cuda())
    assert output_tensor.is_cuda

    # Create on CPU, run on CPU
    einsum_op = EinsumOp(tensor, rule)
    operator = einsum_op.H @ einsum_op
    (output_tensor,) = operator(input_tensor)
    assert output_tensor.is_cpu

    # Create on GPU, run on GPU
    einsum_op = EinsumOp(tensor.cuda(), rule)
    operator = einsum_op.H @ einsum_op
    (output_tensor,) = operator(input_tensor.cuda())
    assert output_tensor.is_cuda

    # Create on GPU, transfer to CPU, run on CPU
    einsum_op = EinsumOp(tensor.cuda(), rule)
    operator = einsum_op.H @ einsum_op
    operator.cpu()
    (output_tensor,) = operator(input_tensor)
    assert output_tensor.is_cpu
