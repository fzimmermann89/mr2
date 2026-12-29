"""Tests for the Dictionary Matching Operator."""

import pytest
import torch
from mr2.operators import DictionaryMatchOp
from mr2.operators.models import InversionRecovery
from mr2.utils import RandomGenerator


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64], ids=['float32', 'complex64'])
@pytest.mark.parametrize('shape', [(5, 4, 3)])
@pytest.mark.parametrize(
    'index_of_scaling_parameter',
    [None, -2, 0],
    ids=['dont_predict_scale', 'predict_scale_negative_index', 'predict_scale'],
)
@pytest.mark.parametrize('batch_size', [1, 1024 * 1024], ids=['batched', 'single_chunk'])
def test_dictionary_matching_op(
    shape: tuple[int], dtype: torch.dtype, index_of_scaling_parameter: int | None, batch_size: int
) -> None:
    """Test dictionary matching."""
    rng = RandomGenerator(2)
    model = InversionRecovery(rng.float32_tensor(5))
    m0 = rng.rand_tensor(shape, dtype=dtype, low=0.2, high=1.0)
    t1 = rng.rand_tensor(shape, dtype=dtype.to_real(), low=0.1, high=1.0)
    (y,) = model(m0, t1)

    operator = DictionaryMatchOp(model, index_of_scaling_parameter=index_of_scaling_parameter, batch_size=batch_size)
    operator.append(m0, t1)

    m0_matched, t1_matched = operator(y)

    if index_of_scaling_parameter is not None:
        torch.testing.assert_close(m0_matched, m0, atol=1e-3, rtol=0.0)
    torch.testing.assert_close(t1_matched, t1, atol=1e-4, rtol=0.0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64], ids=['float32', 'complex64'])
@pytest.mark.parametrize('shape', [(5, 4, 3)])
@pytest.mark.parametrize(
    'index_of_scaling_parameter',
    [None, -2, 0],
    ids=['dont_predict_scale', 'predict_scale_negative_index', 'predict_scale'],
)
def test_dictionary_matching_op_append(
    shape: tuple[int], dtype: torch.dtype, index_of_scaling_parameter: int | None
) -> None:
    """Test dictionary matching with concatenated entries."""
    rng = RandomGenerator(2)
    m0_1 = rng.rand_tensor(shape, dtype=dtype, low=0.2, high=1.0)
    t1_1 = rng.rand_tensor(shape, dtype=dtype.to_real(), low=0.1, high=1.0)

    m0_2 = rng.rand_tensor(shape, dtype=dtype, low=0.2, high=1.0)
    t1_2 = rng.rand_tensor(shape, dtype=dtype.to_real(), low=0.1, high=1.0)

    model = InversionRecovery(rng.float32_tensor(5))

    # dictionary matching when appending the individual tensors
    m0_cat = torch.cat((m0_1, m0_2))
    t1_cat = torch.cat((t1_1, t1_2))
    operator = DictionaryMatchOp(model, index_of_scaling_parameter=index_of_scaling_parameter)
    operator.append(m0_1, t1_1)
    operator.append(m0_2, t1_2)
    (y,) = model(m0_cat, t1_cat)
    m0_matched, t1_matched = operator(y)

    # dictionary matching when appending the concatenated tensors
    operator_cat = DictionaryMatchOp(model, index_of_scaling_parameter=index_of_scaling_parameter)
    operator_cat.append(m0_cat, t1_cat)
    (y_cat,) = model(m0_cat, t1_cat)
    m0_matched_cat, t1_matched_cat = operator(y_cat)

    if index_of_scaling_parameter is not None:
        torch.testing.assert_close(m0_matched, m0_matched_cat, atol=1e-3, rtol=0.0)
    torch.testing.assert_close(t1_matched, t1_matched_cat, atol=1e-4, rtol=0.0)


@pytest.mark.parametrize(
    'index_of_scaling_parameter',
    [None, -2, 0],
    ids=['dont_predict_scale', 'predict_scale_negative_index', 'predict_scale'],
)
def test_dictionary_matching_op_empty_dictionary(index_of_scaling_parameter: int | None) -> None:
    """Test dictionary matching when no entries have been appended before."""
    rng = RandomGenerator(2)
    model = InversionRecovery(rng.float32_tensor(5))

    operator = DictionaryMatchOp(model, index_of_scaling_parameter=index_of_scaling_parameter)
    y = torch.zeros(5, 5, 4, 3)
    with pytest.raises(KeyError, match=r'No keys in the dictionary\. Please first add some x values using `append`\.'):
        _ = operator(y)


def test_dictionary_matching_op_not_differentiable() -> None:
    """Test dictionary matching when the input signal requires gradients."""
    rng = RandomGenerator(2)
    model = InversionRecovery(rng.float32_tensor(5))
    operator = DictionaryMatchOp(model)
    operator.append(torch.ones(5, 4, 3), torch.ones(5, 4, 3))
    y = torch.zeros(5, 5, 4, 3)
    with pytest.raises(ValueError, match='differentiable'):
        _ = operator(y.requires_grad_(True))


@pytest.mark.cuda
def test_dictionary_matching_op_cuda() -> None:
    """Test dictionary matching operator works on CUDA devices."""
    rng = RandomGenerator(2)
    shape = (5, 4, 3)
    ti = rng.float32_tensor(5)
    m0 = rng.rand_tensor(shape, dtype=torch.float32, low=0.2, high=1.0)
    t1 = rng.rand_tensor(shape, dtype=torch.float32, low=0.1, high=1.0)

    # Create on CPU, transfer to GPU, run on GPU.
    model = InversionRecovery(ti)
    (y,) = model(m0, t1)
    operator = DictionaryMatchOp(model)
    operator.append(m0, t1)
    operator.cuda()
    result = operator(y.cuda())
    assert all(tensor.is_cuda for tensor in result)

    # Create directly on GPU, run on GPU.
    model = InversionRecovery(ti.cuda())
    operator = DictionaryMatchOp(model)
    operator.append(m0.cuda(), t1.cuda())
    result = operator(y.cuda())
    assert all(tensor.is_cuda for tensor in result)


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64])
@pytest.mark.parametrize('invalid_value', [0.0, float('nan'), float('inf')])
def test_dictionary_matching_op_invalid_atoms(dtype: torch.dtype, invalid_value: float) -> None:
    """Reject invalid atoms without changing the existing dictionary."""
    operator = DictionaryMatchOp(lambda x: (x.unsqueeze(0).expand(2, -1),))
    operator.append(torch.ones(1, dtype=dtype))
    old_x, old_y = operator.x, operator.y
    with pytest.raises(ValueError, match='finite, positive inverse norms'):
        operator.append(torch.tensor([2.0, invalid_value], dtype=dtype))
    assert operator.x is old_x
    assert operator.y is old_y
    (matched,) = operator(torch.ones(2, 1, dtype=dtype))
    torch.testing.assert_close(matched, torch.ones(1, dtype=dtype))


def test_dictionary_matching_op_single_time_course() -> None:
    """A signal without any voxel dimensions can be matched."""
    model = InversionRecovery(torch.tensor([0.1, 0.5, 2.0]))
    t1 = torch.tensor([0.5, 1.0])
    operator = DictionaryMatchOp(model, index_of_scaling_parameter=0).append(torch.ones(1), t1)
    m0, matched_t1 = operator(3 * model(torch.ones(1), t1)[0][:, 1])
    torch.testing.assert_close(m0, torch.tensor(3.0))
    torch.testing.assert_close(matched_t1, torch.tensor(1.0))
