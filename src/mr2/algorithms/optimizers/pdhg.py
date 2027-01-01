"""Primal-Dual Hybrid Gradient Algorithm (PDHG)."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from mr2.algorithms.optimizers.OptimizerStatus import OptimizerStatus
from mr2.operators import (
    IdentityOp,
    LinearOperator,
    LinearOperatorMatrix,
    ProximableFunctional,
    ProximableFunctionalSeparableSum,
    ScaledProximableFunctional,
    ZeroOp,
)
from mr2.operators.functionals import ZeroFunctional
from mr2.operators.functionals.L2NormSquared import L2NormSquared
from mr2.utils.dot import dot


@dataclass
class PDHGStatus(OptimizerStatus):
    """Status of the PDHG algorithm."""

    objective: Callable[[*tuple[torch.Tensor, ...]], torch.Tensor]
    dual_stepsize: float | torch.Tensor
    primal_stepsize: float | torch.Tensor
    relaxation: float | torch.Tensor
    relaxed: Sequence[torch.Tensor]
    duals: Sequence[torch.Tensor]


def _norm_squared(*values: torch.Tensor) -> torch.Tensor:
    """Calculate the squared L2 norm of the stack of tensors."""
    return dot(values, values).real


def _use_gram(
    f: ProximableFunctionalSeparableSum, operator: LinearOperatorMatrix, x: Sequence[torch.Tensor]
) -> tuple[ProximableFunctionalSeparableSum, LinearOperatorMatrix, LinearOperatorMatrix]:
    r"""Replace :math:`A` by :math:`A^H A` and :math:`y` by :math:`A^H y` in all terms :math:`w\|Ax_j - y\|_2^2`.

    Returns the functionals and the operators for the dual and the primal update, see `pdhg`.
    """
    functionals, forward, adjoint = list(f), [list(row) for row in operator], [list(row) for row in operator.H]
    for i, (functional, row) in enumerate(zip(f, operator, strict=True)):
        scale = torch.tensor(1.0)
        while isinstance(functional, ScaledProximableFunctional):
            scale, functional = scale * functional.scale, functional.functional
        match functional, [j for j, op in enumerate(row) if not isinstance(op, ZeroOp) or op.keep_shape]:
            case L2NormSquared(weight=w, target=y, divide_by_n=False), [j] if scale.ndim == w.ndim == 0:
                y = y + 0 * row[j](x[j])[0]  # the target can be a scalar or broadcasted
                functionals[i] = scale * w.abs().square() * L2NormSquared(target=row[j].H(y)[0])
                forward[i][j], adjoint[j][i] = row[j].gram, IdentityOp()
    return ProximableFunctionalSeparableSum(*functionals), LinearOperatorMatrix(forward), LinearOperatorMatrix(adjoint)


def pdhg(
    f: ProximableFunctionalSeparableSum | ProximableFunctional | None,
    g: ProximableFunctionalSeparableSum | ProximableFunctional | None,
    operator: LinearOperator | LinearOperatorMatrix | None,
    initial_values: Sequence[torch.Tensor],
    max_iterations: int = 32,
    tolerance: float = 0,
    primal_stepsize: float | torch.Tensor | None = None,
    dual_stepsize: float | torch.Tensor | None = None,
    relaxation: float = 1.0,
    initial_relaxed: Sequence[torch.Tensor] | None = None,
    initial_duals: Sequence[torch.Tensor] | None = None,
    callback: Callable[[PDHGStatus], bool | None] | None = None,
) -> tuple[torch.Tensor, ...]:
    r"""Primal-Dual Hybrid Gradient Algorithm (PDHG).

    Solves the minimization problem

        :math:`\min_x f(K x) + g(x)`

    with linear operator :math:`K` and proper, convex, lower-semicontinous functionals :math:`f` and :math:`g`.

    PDHG is a primal-dual algorithm that performs the following steps

    .. math::

        z_{k+1} = \mathrm{prox}_{\sigma f^{\ast}}(z_k + \sigma K \bar{x}_k),
        x_{k+1} = \mathrm{prox}_{\tau g}(x_k - \tau K^H z_{k+1}),
        \bar{x}_{k+1} = x_{k+1} + \theta(x_{k+1} - x_k),

    where :math:`\mathrm{prox}` denotes the proximal operator and :math:`f^{\ast}` is the
    convex conjugate of the functional :math:`f`. Thereby, :math:`\tau` and :math:`\sigma`
    are the primal and dual step sizes, respectively (see further below) and :math:`\theta\in [0,1]`.

    The operator can be supplied as a `~mr2.operators.LinearOperator` or as a
    :math:`m\times n` -`~mr2.operators.LinearOperatorMatrix`
    (you can use ``A | B`` for horizontal, ``A % B`` for vertical stacking).
    :math:`f` and :math:`g` can be single functionals or a `~mr2.operators.ProximableFunctionalSeparableSum` of m or n
    functionals, respectively (build with ``f | g``).

    Thus, this implementation solves the problem

        :math:`\min_{x=(x_1,\ldots,x_n)} \sum_{i=1}^m f_i\big( (Kx)_i\big) + \sum_{j=1}^n g_j(x_j)`.

    For a row :math:`f_i(z) = w\|z-y\|_2^2` with a single linear operator :math:`A`, the update of the dual variable is

        :math:`p_{k+1} = \big(p_k + \sigma (A \bar{x}_k - y)\big) / \big(1 + \sigma / (2 w)\big)`.

    As only :math:`q = A^H p` is required to update :math:`x`, we apply :math:`A^H` to both sides and store :math:`q`:

        :math:`q_{k+1} = \big(q_k + \sigma (A^H A \bar{x}_k - A^H y)\big) / \big(1 + \sigma / (2 w)\big)`.

    The iterates :math:`x_k` are unchanged, but the gram of :math:`A` is faster and no variables in k-space are updated.
    It is used if :math:`w` and the dual step size are scalars. The dual variable of such a row is thus :math:`A^H p`.

    If neither primal nor dual step size are supplied, they are both chosen as :math:`0.95/||K||_2`.
    If only one of them is supplied, the other is chosen such that

        :math:`\tau \sigma = 0.95/||K||_2^2`,

    where :math:`||K||_2` denotes the operator-norm of :math:`K`.
    Note that the computation of the operator-norm can be computationally expensive and
    that if no stepsizes are provided, the algorithm runs a power iteration to obtain the
    upper bound for the stepsizes.

    If the operator norm is zero, each omitted step size is set to ``1.0``.

    For a warm start, the initial relaxed primal and dual variables can be supplied.
    These might be obtained from the status object of a previous run.

    Parameters
    ----------
    f
        Functional `f` in the problem definition. If set to None, it is interpreted as the zero-functional.
    g
        Functional `g` in the problem definition. If set to None, it is interpreted as the zero-functional.
    operator
        Linear operator or matrix of linear operators;
        if set to `None`, it is interpreted as the Identity-operator.
    initial_values
        initial guess of the solution.
    max_iterations
        maximum number of iterations.
    tolerance
        tolerance for relative change of the primal solution; if set to zero, `max_iterations` of pdhg are run.
    dual_stepsize
        dual step size.
    primal_stepsize
        primal step size.
    relaxation
        relaxation parameter, ``1.0`` is no relaxation.
    initial_relaxed
        relaxed primals, used for warm start.
    initial_duals
        dual variables, used for warm start. These have to be from the status of a run with the same `f` and `operator`.
    callback
        callback function called after each iteration. This can be used to monitor the progress of the algorithm.
        If it returns `False`, the algorithm stops at that iteration.
    """
    return _pdhg(
        f=f,
        g=g,
        operator=operator,
        initial_values=initial_values,
        max_iterations=max_iterations,
        tolerance=tolerance,
        primal_stepsize=primal_stepsize,
        dual_stepsize=dual_stepsize,
        relaxation=relaxation,
        initial_relaxed=initial_relaxed,
        initial_duals=initial_duals,
        callback=callback,
    )


def _pdhg(
    f: ProximableFunctionalSeparableSum | ProximableFunctional | None,
    g: ProximableFunctionalSeparableSum | ProximableFunctional | None,
    operator: LinearOperator | LinearOperatorMatrix | None,
    initial_values: Sequence[torch.Tensor],
    max_iterations: int = 32,
    tolerance: float = 0,
    primal_stepsize: float | torch.Tensor | None = None,
    dual_stepsize: float | torch.Tensor | None = None,
    relaxation: float = 1.0,
    initial_relaxed: Sequence[torch.Tensor] | None = None,
    initial_duals: Sequence[torch.Tensor] | None = None,
    callback: Callable[[PDHGStatus], bool | None] | None = None,
    *,
    _on_iteration: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run PDHG with an optional internal scalar iteration hook."""
    if f is None and g is None:
        warnings.warn(
            'Both f and g are None. The objective is constant. Returning x0 as a possible solution', stacklevel=3
        )
        return tuple(initial_values)

    if operator is None:
        # Use identity operator if no operator is supplied
        n_rows = len(f) if isinstance(f, ProximableFunctionalSeparableSum) else 1
        n_columns = len(g) if isinstance(g, ProximableFunctionalSeparableSum) else 1
        if f is None:
            n_rows = len(initial_values)
        if g is None:
            n_columns = len(initial_values)
        if n_rows != n_columns:
            raise ValueError('If operator is None, the number of elements in f and g should be the same')
        operator_matrix = LinearOperatorMatrix.from_diagonal(*((IdentityOp(),) * n_rows))
    else:
        if isinstance(operator, LinearOperator):
            # We always use a matrix of operators for homogeneous handling
            operator_matrix = LinearOperatorMatrix.from_diagonal(operator)
        else:
            operator_matrix = operator
        n_rows, n_columns = operator_matrix.shape

    if len(initial_values) != n_columns:
        raise ValueError('initial_values length must match number of columns')
    if initial_relaxed is not None and len(initial_relaxed) != n_columns:
        raise ValueError('initial_relaxed length must match number of columns')
    if initial_duals is not None and len(initial_duals) != n_rows:
        raise ValueError('initial_duals length must match number of rows')

    # We always use a separable sum for homogeneous handling, even if it is just a ZeroFunctional
    if f is None:
        f_sum: ProximableFunctionalSeparableSum = ProximableFunctionalSeparableSum(*(ZeroFunctional(),) * n_rows)
    elif isinstance(f, ProximableFunctional):
        f_sum = ProximableFunctionalSeparableSum(f)
    else:
        f_sum = f

    if len(f_sum) != n_rows:
        raise ValueError('Number of rows in operator does not match number of functionals in f')

    if g is None:
        g_sum: ProximableFunctionalSeparableSum = ProximableFunctionalSeparableSum(*(ZeroFunctional(),) * n_columns)
    elif isinstance(g, ProximableFunctional):
        g_sum = ProximableFunctionalSeparableSum(g)
    else:
        g_sum = g

    if len(g_sum) != n_columns:
        raise ValueError('Number of columns in operator does not match number of functionals in g')

    if primal_stepsize is None or dual_stepsize is None:
        # choose primal and dual step size such that their product is 1/|operator|**2
        # to ensure convergence
        safety_factor = 0.95

        operator_norm = operator_matrix.operator_norm(*[torch.randn_like(v) for v in initial_values]).amax()
        norm_sq = operator_norm.square()

        if operator_norm == 0:
            primal_stepsize_ = torch.as_tensor(1.0 if primal_stepsize is None else primal_stepsize)
            dual_stepsize_ = torch.as_tensor(1.0 if dual_stepsize is None else dual_stepsize)
        elif primal_stepsize is None and dual_stepsize is None:
            primal_stepsize_ = dual_stepsize_ = safety_factor / operator_norm
        elif primal_stepsize is None and dual_stepsize is not None:
            dual_stepsize_ = torch.as_tensor(dual_stepsize)
            primal_stepsize_ = safety_factor / (norm_sq * dual_stepsize_)
        elif dual_stepsize is None and primal_stepsize is not None:
            primal_stepsize_ = torch.as_tensor(primal_stepsize)
            dual_stepsize_ = safety_factor / (norm_sq * primal_stepsize_)
    else:
        primal_stepsize_ = torch.as_tensor(primal_stepsize)
        dual_stepsize_ = torch.as_tensor(dual_stepsize)

    dual_sum, forward, adjoint = f_sum, operator_matrix, operator_matrix.H
    if dual_stepsize_.ndim == 0:
        dual_sum, forward, adjoint = _use_gram(f_sum, operator_matrix, initial_values)

    primals = initial_values
    primals_relaxed = initial_values if initial_relaxed is None else initial_relaxed
    duals = (0 * forward)(*initial_values) if initial_duals is None else initial_duals
    for i in range(max_iterations):
        steps = forward(*primals_relaxed)
        duals = tuple(dual + dual_stepsize_ * step for dual, step in zip(duals, steps, strict=True))
        duals = dual_sum.prox_convex_conj(*duals, sigma=dual_stepsize_)

        steps = adjoint(*duals)
        primals_new = tuple(primal - primal_stepsize_ * step for primal, step in zip(primals, steps, strict=True))
        primals_new = g_sum.prox(*primals_new, sigma=primal_stepsize_)
        primals_relaxed = tuple(
            primal_new + relaxation * (primal_new - primal)
            for primal, primal_new in zip(primals, primals_new, strict=False)
        )

        if _on_iteration is not None:
            _on_iteration(i + 1)

        # check if the solution is already accurate enough
        if tolerance != 0:
            change_squared = _norm_squared(*[(old - new) for old, new in zip(primals, primals_new, strict=True)])
            primals_new_squared = _norm_squared(*primals_new)
            if change_squared < tolerance**2 * primals_new_squared:
                return tuple(primals_new)

        primals = primals_new

        if callback is not None:
            status = PDHGStatus(
                iteration_number=i,
                dual_stepsize=dual_stepsize_,
                primal_stepsize=primal_stepsize_,
                relaxation=relaxation,
                duals=duals,
                solution=tuple(primals),
                relaxed=primals_relaxed,
                objective=lambda *x: f_sum(*operator_matrix(*x))[0] + g_sum(*x)[0],
            )
            continue_iterations = callback(status)
            if continue_iterations is False:
                break

    return tuple(primals)
