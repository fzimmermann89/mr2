"""Pseudoinverse actions, exact formulas and constant-rank implicit gradients."""

import pytest
import torch
from mr2.data import KTrajectory, SpatialDimension
from mr2.operators import (
    CartesianMaskingOp,
    CartesianSamplingOp,
    DensityCompensationOp,
    EinsumOp,
    FastFourierOp,
    IdentityOp,
    LinearOperator,
    LinearOperatorMatrix,
    PatchOp,
    PCACompressionOp,
    SensitivityOp,
    ZeroOp,
    ZeroPadOp,
)


def matrix(m: int, n: int, rank: int, dtype: torch.dtype) -> torch.Tensor:
    """Build a matrix with a controlled nonzero spectrum and a known rank."""
    generator = torch.Generator().manual_seed(19)
    u = torch.linalg.qr(torch.randn(m, rank, dtype=dtype, generator=generator)).Q
    v = torch.linalg.qr(torch.randn(n, rank, dtype=dtype, generator=generator)).Q
    return (u * torch.linspace(1, 2, rank, dtype=u.real.dtype)) @ v.mH


@pytest.mark.parametrize(
    ('m', 'n', 'rank', 'dtype'),
    [(5, 3, 3, torch.float64), (3, 5, 3, torch.complex128), (5, 4, 2, torch.complex128), (3, 3, 0, torch.float64)],
)
def test_dense_reference(m: int, n: int, rank: int, dtype: torch.dtype) -> None:
    """Converged actions satisfy the four MP identities, including singular cases."""
    a = matrix(m, n, rank, dtype)
    op = EinsumOp(a)
    p = op.pinv(tolerance=1e-10)
    assert isinstance(p, LinearOperator)
    b = torch.randn(m, dtype=dtype)
    u = torch.randn(n, dtype=dtype)
    x = p(b)[0]
    torch.testing.assert_close(x, torch.linalg.pinv(a) @ b, atol=1e-9, rtol=1e-9)
    ap, pa = op @ p, p @ op
    torch.testing.assert_close(ap(op(u)[0])[0], op(u)[0], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(pa(x)[0], x, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(torch.vdot(x, u), torch.vdot(b, p.H(u)[0]), atol=1e-9, rtol=1e-9)
    c, v = torch.randn_like(b), torch.randn_like(u)
    torch.testing.assert_close(torch.vdot(ap(b)[0], c), torch.vdot(b, ap(c)[0]), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(torch.vdot(pa(u)[0], v), torch.vdot(u, pa(v)[0]), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    ('shape', 'dtype'), [((5, 3, 3), torch.float64), ((3, 5, 3), torch.complex128), ((5, 4, 2), torch.complex128)]
)
def test_parameter_gradients(shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    """Constant-rank factor gradients include residual and moving-nullspace terms."""
    m, n, rank = shape
    a = matrix(m, n, rank, dtype)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    left = (u[:, :rank] * s[:rank]).detach().requires_grad_()
    right = vh[:rank].detach().requires_grad_()
    b = torch.randn(m, dtype=dtype, requires_grad=True)
    g = torch.randn(n, dtype=dtype)
    value = left @ right
    actual = EinsumOp(value).pinv(tolerance=1e-10)(b)[0]
    expected = torch.linalg.pinv(value) @ b
    grads = torch.autograd.grad(actual, (left, right, b), g, retain_graph=True)
    refs = torch.autograd.grad(expected, (left, right, b), g)
    for grad, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(grad, ref, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def test_shared_and_derived_coefficients(device: str) -> None:
    """The solution and gradients for a shared coefficient and RHS agree with a dense solve."""
    a = matrix(4, 3, 3, torch.complex128).to(device).requires_grad_()
    b = torch.randn(4, dtype=a.dtype, device=device, requires_grad=True)
    op = EinsumOp(a) + EinsumOp(2 * a)
    actual = op.pinv(tolerance=1e-11)(b)[0]
    expected = torch.linalg.pinv(3 * a) @ b
    g = torch.randn_like(expected)
    grads = torch.autograd.grad(actual, (a, b), g)
    refs = torch.autograd.grad(expected, (a, b), g)
    torch.testing.assert_close((actual, *grads), (expected, *refs), check_device=True, atol=1e-8, rtol=1e-8)


def test_moving_nullspace() -> None:
    """A(t)=[1,t] has a smooth pseudoinverse, including at t=0."""
    t = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    a = torch.stack((torch.ones_like(t), t))[None]
    x = EinsumOp(a).pinv()(torch.ones(1, dtype=t.dtype))[0]
    torch.testing.assert_close(torch.autograd.grad(x[1], t)[0], torch.ones_like(t))


def test_reuse_and_snapshot() -> None:
    """An invocation preserves its coefficients; subsequent calls see replacements."""
    a = torch.eye(2, dtype=torch.float64)
    op = EinsumOp(a)
    p = op.pinv()
    b = torch.tensor([1.0, 2.0], dtype=a.dtype, requires_grad=True)
    old = p(b)[0]
    scale = torch.tensor(2.0, dtype=a.dtype, requires_grad=True)
    op.matrix = scale * a
    new = p(b)[0]
    torch.testing.assert_close(new, b / scale)
    torch.testing.assert_close(torch.autograd.grad(old.sum(), b)[0], torch.ones_like(b))
    torch.testing.assert_close(torch.autograd.grad(new.sum(), scale)[0], -b.sum() / scale.square())


def test_mutation_is_rejected() -> None:
    """In-place changes to fixed buffers between forward/backward are detected."""
    a = torch.eye(3, dtype=torch.float64)
    b = torch.ones(3, dtype=a.dtype, requires_grad=True)
    x = EinsumOp(a).pinv()(b)[0]
    a.add_(1)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        x.sum().backward()


def test_singular_backward() -> None:
    """Data in the left nullspace still has a nonzero input gradient."""
    a = torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    b = torch.tensor([0.0, 3.0], dtype=a.dtype, requires_grad=True)
    x = EinsumOp(a).pinv()(b)[0]
    torch.testing.assert_close(torch.autograd.grad(x.sum(), b)[0], torch.tensor([1.0, 0.0], dtype=a.dtype))


def test_numerical_failures() -> None:
    """Failures are explicit and tolerance is never replaced by damping."""
    op = EinsumOp(torch.diag(torch.tensor([1.0, 2.0], dtype=torch.float64)))
    with pytest.raises(RuntimeError, match='did not meet tolerance'):
        op.pinv(max_iterations=1)(torch.ones(2, dtype=torch.float64))
    for value in [float('nan'), float('inf')]:
        with pytest.raises(RuntimeError, match='Nonfinite'):
            op.pinv()(torch.full((2,), value, dtype=torch.float64))
    for tolerance in [-1.0, float('nan')]:
        with pytest.raises(ValueError):
            IdentityOp().pinv(tolerance=tolerance)
    for iterations in [0, True]:
        with pytest.raises(ValueError):
            IdentityOp().pinv(max_iterations=iterations)


@pytest.mark.parametrize('operator', [ZeroPadOp, FastFourierOp])
def test_pad_fft_shortcut(operator: type[ZeroPadOp] | type[FastFourierOp]) -> None:
    """Padding, cropping and mixed axes have adjoint pseudoinverses."""
    original, encoded = (3, 4), (4, 3)
    op = operator((-2, -1), original, encoded)
    basis = torch.eye(12, dtype=torch.complex128).reshape(-1, *original)
    dense = torch.stack([op(v)[0].flatten() for v in basis], -1)
    b = torch.randn(encoded, dtype=torch.complex128)
    torch.testing.assert_close(op.pinv()(b)[0].flatten(), torch.linalg.pinv(dense) @ b.flatten())
    with pytest.raises(ValueError, match='declared encoding'):
        op.pinv()(torch.empty(original))
    with pytest.raises(ValueError, match='declared reconstruction'):
        op.pinv().H(b)


def test_patch_shortcut() -> None:
    """Unequal overlap and uncovered coordinates agree with a dense reference."""
    op = PatchOp(-1, 3, stride=2, dilation=2, domain_size=8)
    dense = torch.stack([op(v)[0].flatten() for v in torch.eye(8, dtype=torch.float64)], -1)
    b = torch.randn(op(torch.ones(8))[0].shape, dtype=torch.float64, requires_grad=True)
    p = op.pinv()
    torch.testing.assert_close(p(b)[0], torch.linalg.pinv(dense) @ b.flatten())
    g = torch.randn(8, dtype=b.dtype)
    torch.testing.assert_close(torch.autograd.grad(p(b)[0], b, g)[0], p.H(g)[0])
    with pytest.raises(ValueError, match='domain_size'):
        PatchOp(-1, 3).pinv()


def test_pca() -> None:
    """PCA rows remain orthonormal under varimax."""
    op = PCACompressionOp(torch.randn(20, 5, dtype=torch.complex128), 3, rotate=True)
    y = torch.randn(4, 3, dtype=torch.complex128)
    torch.testing.assert_close(op(op.pinv()(y)[0])[0], y)


def test_sensitivity_gradients() -> None:
    """Live normalized sensitivities support repeated parameter and input gradients."""
    csm = torch.randn(3, 1, 1, 4, dtype=torch.complex128, requires_grad=True)
    op = SensitivityOp(csm)
    p = op.pinv()
    y = torch.randn_like(csm, requires_grad=True)
    assert torch.autograd.gradcheck(lambda c, b: SensitivityOp(c).pinv()(b), (csm, y), fast_mode=True)
    with torch.no_grad():
        csm[..., 0] = 0
    x = p(y)[0]
    assert x[..., 0].count_nonzero() == 0
    assert all(grad.isfinite().all() for grad in torch.autograd.grad(x.real.sum(), (csm, y)))
    with pytest.raises(ValueError, match='noncoil'):
        p.H(torch.ones(1, 1, 1, 1, dtype=csm.dtype))


def test_sensitivity_power_range() -> None:
    """Nonzero maps remain invertible when their squared magnitude is out of range."""
    csm = torch.tensor([1e-23, 1e23], dtype=torch.complex64).expand(2, 1, 1, 2)
    p = SensitivityOp(csm).pinv()
    image = torch.ones_like(csm[:1])
    torch.testing.assert_close(p(csm)[0], image)
    torch.testing.assert_close(p.H(image)[0] * csm, torch.full_like(csm, 0.5))


@pytest.mark.parametrize('kind', ['identity', 'dcf', 'mask'])
def test_diagonal_shortcuts(kind: str) -> None:
    """Nonbinary and zero diagonals use live zero-safe reciprocals."""
    weights = torch.tensor([2.0, 0.0, -3.0], dtype=torch.float64, requires_grad=True)
    op = {
        'identity': lambda: IdentityOp() * weights,
        'dcf': lambda: DensityCompensationOp(weights),
        'mask': lambda: CartesianMaskingOp(weights),
    }[kind]()
    p = op.pinv()
    y = torch.randn(2, 3, dtype=torch.float64)
    x = torch.vmap(p)(y)[0]
    torch.testing.assert_close(x, y * torch.tensor([0.5, 0, -1 / 3], dtype=y.dtype), rtol=1e-12, atol=1e-12)
    grad = torch.autograd.grad(x.sum(), weights)[0]
    assert torch.isfinite(grad).all()
    with pytest.raises(ValueError, match='expand'):
        p(torch.ones(1))


def test_scalar_and_zero() -> None:
    """Complex scalar inversion and shaped zeros preserve data derivatives."""
    op = EinsumOp(matrix(3, 2, 2, torch.complex128))
    c = torch.tensor(2 + 1j, dtype=torch.complex128, requires_grad=True)
    y = torch.randn(3, dtype=c.dtype)
    torch.testing.assert_close((c * op).pinv()(y)[0], op.pinv()(y)[0] / c)
    assert torch.autograd.gradcheck(lambda scale: (scale * op).pinv(tolerance=1e-10)(y), (c,), fast_mode=True)
    y = torch.ones(3, requires_grad=True)
    x = ZeroOp(keep_shape=True).pinv()(y)[0]
    torch.testing.assert_close(torch.autograd.grad(x.sum(), y)[0], torch.zeros_like(y))
    with pytest.raises(ValueError, match='shape-free'):
        ZeroOp().pinv()


@pytest.mark.parametrize('adjoint', [False, True])
def test_complex_operator_real_input(adjoint: bool) -> None:
    """A real leaf receives the real part of its complex data gradient."""
    b = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    for op, scale in [(IdentityOp() * 2j, 2j), (IdentityOp() + 2j * IdentityOp(), 1 + 2j)]:
        p = op.pinv()
        actual = (p.H if adjoint else p)(b)[0]
        expected = b / (scale.conjugate() if adjoint else scale)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.imag.sum(), b)[0], torch.autograd.grad(expected.imag.sum(), b)[0]
        )


def test_tuple_actions() -> None:
    """Coupled tuple solutions and both composition orders retain all components."""
    a = IdentityOp() | IdentityOp()
    p = a.pinv(tolerance=1e-10)
    b = torch.randn(4, dtype=torch.float64)
    torch.testing.assert_close(p(b), (b / 2, b / 2))
    torch.testing.assert_close((a @ p)(b)[0], b)
    torch.testing.assert_close((p @ a)(b, -b), (torch.zeros_like(b), torch.zeros_like(b)))
    diagonal = LinearOperatorMatrix.from_diagonal(IdentityOp(), 2 * IdentityOp())
    torch.testing.assert_close(diagonal.pinv(max_iterations=1)(b, b), (b, b / 2))


@pytest.mark.parametrize(
    ('dtype', 'scale'),
    [(torch.float32, 1e-23), (torch.complex64, 1e20), (torch.float64, 1e-200), (torch.float64, 1e200)],
)
def test_scaled_rhs(dtype: torch.dtype, scale: float) -> None:
    """Solvable systems stay solvable when CG inner products would underflow or overflow."""
    a = matrix(5, 3, 3, dtype)
    b = torch.randn(5, dtype=dtype, generator=torch.Generator().manual_seed(7))
    actual = EinsumOp(a).pinv()(b * scale)[0]
    torch.testing.assert_close(actual / scale, torch.linalg.pinv(a) @ b, atol=2e-5, rtol=2e-5)


def test_float32_residual() -> None:
    """The recursive CG residual can underestimate the actual normal residual."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(200, 100, generator=generator) / 200**0.5
    b = torch.randn(200, generator=generator)
    x = EinsumOp(a).pinv()(b)[0]
    assert (a.T @ (b - a @ x)).norm() <= 1e-6 * (a.T @ b).norm()


def test_batched_sampling() -> None:
    """Average duplicates per batch, ignoring outside samples and empty coordinates."""
    coordinates = torch.tensor([[-1.0, -1.0, 0.0, 3.0], [3.0, 3.0, 0.0, 0.0]])
    trajectory = KTrajectory(
        kz=torch.zeros(1, 1, 1, 1, 1), ky=torch.zeros(1, 1, 1, 1, 1), kx=coordinates.reshape(2, 1, 1, 1, 4)
    )
    with pytest.warns(UserWarning, match='outside'):
        op = CartesianSamplingOp(SpatialDimension(1, 1, 2), trajectory)
    y = torch.tensor([[3.0, 7.0, 11.0, 99.0], [99.0, 5.0, 3.0, 7.0]]).reshape(2, 1, 1, 1, 4)
    expected = torch.tensor([[5.0, 11.0], [0.0, 5.0]])
    torch.testing.assert_close(op.pinv()(y)[0].reshape(2, 2), expected)


def test_zero_scalar_live_update() -> None:
    """A live scalar becoming zero avoids a pointless nonzero inverse solve."""
    scale = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    op = scale * EinsumOp(torch.diag(torch.tensor([1.0, 2.0], dtype=scale.dtype)))
    p = op.pinv(max_iterations=1)
    with torch.no_grad():
        scale.zero_()
    b = torch.ones(2, dtype=scale.dtype, requires_grad=True)
    torch.testing.assert_close(p(b)[0], torch.zeros_like(b))
    torch.testing.assert_close(torch.autograd.grad(p(b)[0].sum(), b)[0], torch.zeros_like(b))


def test_tuple_parameter_gradients() -> None:
    """Solve for a scalar and a vector after changing a cached block's scale."""
    scale = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    column = EinsumOp(scale.new_tensor([[1.0], [0.0]]))
    source = (scale * column) | IdentityOp()
    inverse = source.pinv(tolerance=1e-10)
    _ = source.gram
    with torch.no_grad():
        scale.add_(1)
    b = torch.tensor([1.0, 2.0], dtype=scale.dtype, requires_grad=True)
    actual = inverse(b)
    first = b[:1] / (1 + scale.square())
    expected = (scale * first, torch.cat((first, b[1:])))
    torch.testing.assert_close(actual, expected)
    g = (torch.ones_like(b[:1]), -torch.ones_like(b))
    torch.testing.assert_close(torch.autograd.grad(actual, (scale, b), g), torch.autograd.grad(expected, (scale, b), g))
