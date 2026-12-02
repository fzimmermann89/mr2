"""Tests for the LookupTableOp."""

import pytest
import torch
from mr2.operators import LookupTableOp
from mr2.operators.SignalModel import SignalModel
from mr2.utils.interpolate import _interp_along_axis


class DummySignalModel(SignalModel[torch.Tensor, torch.Tensor, torch.Tensor]):
    """Simple signal model for lookup-table tests."""

    def forward(self, m0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor) -> tuple[torch.Tensor,]:
        """Return a simple signal depending on m0, p1, and p2."""
        return (m0 * torch.stack((1 + p1 + 2 * p2.square(), 2 - p1 + p2.square()), dim=0),)


def test_lookup_table_op_interpolation() -> None:
    """LookupTableOp approximates the underlying signal model on a fine grid."""

    model = DummySignalModel()

    operator = LookupTableOp(
        model,
        parameter_ranges=((0.0, 1.0, 3), (0.0, 2.0, 1001)),
        index_of_scaling_parameter=0,
    )

    m0 = torch.tensor([[[2.0], [3.0]]])
    p1 = torch.tensor([[[0.25], [0.75]]])
    p2 = torch.tensor([[[0.5, 1.5]]])

    (result,) = operator(m0, p1, p2)
    (expected,) = model(m0, p1, p2)

    torch.testing.assert_close(result, expected, atol=5e-5, rtol=5e-5)


def test_lookup_table_op_complex_interpolation() -> None:
    """LookupTableOp interpolates complex-valued outputs."""

    def model(p1: torch.Tensor, p2: torch.Tensor) -> tuple[torch.Tensor]:
        return (torch.stack((1j * p1 + p2, p1 - 2j * p2), dim=0),)

    operator = LookupTableOp(
        model,
        parameter_ranges=((0.0, 1.0, 3), (0.0, 2.0, 1001)),
    )

    p1 = torch.tensor([[[0.25], [0.75]]])
    p2 = torch.tensor([[[0.5, 1.5]]])

    (result,) = operator(p1, p2)
    (expected,) = model(p1, p2)

    torch.testing.assert_close(result, expected, atol=5e-5, rtol=5e-5)


@pytest.mark.cuda
def test_lookup_table_op_cuda() -> None:
    """LookupTableOp works on CUDA."""
    model = DummySignalModel()
    operator = LookupTableOp(
        model,
        parameter_ranges=((0.0, 1.0, 4), (0.0, 2.0, 1001)),
        index_of_scaling_parameter=0,
    )
    operator.cuda()

    m0 = torch.tensor([[2.0, 3.0]], device='cuda')
    p1 = torch.tensor([[0.25, 0.75]], device='cuda')
    p2 = torch.tensor([[0.5, 1.5]], device='cuda')

    (result,) = operator(m0, p1, p2)
    (expected,) = model(m0, p1, p2)

    assert result.is_cuda
    torch.testing.assert_close(result, expected)


def test_lookup_table_op_autograd() -> None:
    """LookupTableOp supports autograd through the interpolated parameters."""
    model = DummySignalModel()
    operator = LookupTableOp(
        model,
        parameter_ranges=((0.0, 1.0, 4), (0.0, 2.0, 1001)),
        index_of_scaling_parameter=0,
    )

    m0 = torch.tensor([[2.0, 3.0]], requires_grad=True)
    p1 = torch.tensor([[0.25, 0.75]], requires_grad=True)
    p2 = torch.tensor([[0.5, 1.5]], requires_grad=True)

    (result,) = operator(m0, p1, p2)
    loss = result.square().sum()
    gradients = torch.autograd.grad(loss, (m0, p1, p2))

    m0_ref = m0.detach().clone().requires_grad_(True)
    p1_ref = p1.detach().clone().requires_grad_(True)
    p2_ref = p2.detach().clone().requires_grad_(True)
    (expected,) = model(m0_ref, p1_ref, p2_ref)
    expected_loss = expected.square().sum()
    expected_gradients = torch.autograd.grad(expected_loss, (m0_ref, p1_ref, p2_ref))

    (expected_result,) = model(m0, p1, p2)
    torch.testing.assert_close(result, expected_result, atol=5e-5, rtol=5e-5)
    for gradient, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, expected_gradient, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64])
def test_lookup_table_op_matches_iterative_interpolation(dtype: torch.dtype) -> None:
    """The two-axis path preserves values, reverse gradients, and JVPs."""
    generator = torch.Generator().manual_seed(0)
    table = torch.randn(2, 5, 4, 5, dtype=dtype, generator=generator, requires_grad=True)

    def model(_x: torch.Tensor, scale: torch.Tensor, _y: torch.Tensor) -> tuple[torch.Tensor]:
        return (scale * table,)

    operator = LookupTableOp(model, ((0.0, 4.0, 4), (0.0, 5.0, 5)), index_of_scaling_parameter=1)
    # Construction uses linspace, but interpolation works with stored nonuniform axes.
    x_axis = torch.tensor([0.0, 0.5, 2.0, 4.0])
    y_axis = torch.tensor([0.0, 1.0, 1.5, 3.0, 5.0])
    operator._grid_axes[0] = x_axis
    operator._grid_axes[1] = y_axis

    def reference(x: torch.Tensor, scale: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor]:
        x, scale, y = torch.broadcast_tensors(x, scale, y)
        samples = table.permute(2, 3, 0, 1).expand(x.numel(), 4, 5, 2, 5)
        along_x = _interp_along_axis(x.flatten(), x_axis, samples, axis=1)
        along_y = _interp_along_axis(y.flatten(), y_axis, along_x, axis=1)
        return (scale * along_y.reshape(*x.shape, 2, 5).movedim((-2, -1), (0, 1)),)

    # Both axes cover queries below, on, between, and above their knots.
    x = torch.tensor([[-1.0], [0.0], [0.5], [1.0], [4.0], [6.0]], requires_grad=True)
    y = torch.tensor([[-1.0, 0.0, 1.5, 2.0, 5.0, 6.0]], requires_grad=True)
    scale = torch.tensor([[[0.5]], [[2.0]]], requires_grad=True)
    inputs = (x, scale, y)
    tangents = tuple(torch.randn(p.shape, generator=generator) for p in inputs)

    (result,), (jvp,), *_ = torch.func.jvp(operator, inputs, tangents)
    (expected,), (expected_jvp,), *_ = torch.func.jvp(reference, inputs, tangents)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(jvp, expected_jvp)

    cotangent = torch.randn(result.shape, dtype=dtype, generator=generator)
    gradients = torch.autograd.grad(result, (*inputs, table), cotangent)
    expected_gradients = torch.autograd.grad(expected, (*inputs, table), cotangent)
    torch.testing.assert_close(gradients, expected_gradients, atol=2e-5, rtol=1e-5)
