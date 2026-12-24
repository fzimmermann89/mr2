"""Conjugate gradient data consistency."""

from typing import overload

import torch
from torch.nn import Module, Parameter

from mr2.data.CsmData import CsmData
from mr2.data.KData import KData
from mr2.operators.ConjugateGradientOp import ConjugateGradientOp
from mr2.operators.FourierOp import FourierOp
from mr2.operators.LinearOperator import LinearOperator
from mr2.operators.SensitivityOp import SensitivityOp


class ConjugateGradientDC(Module):
    """Conjugate gradient data consistency."""

    def __init__(
        self, initial_regularization_weight: torch.Tensor | float, tolerance: float = 1e-6, max_iterations: int = 100
    ) -> None:
        """Initialize the conjugate gradient data consistency.

        Parameters
        ----------
        initial_regularization_weight
            Initial regularization weight. The regularization weight is a trainable parameter.
            Must be a positive scalar.
        tolerance
            Relative tolerance of the conjugate gradient algorithm, see `~mr2.operators.ConjugateGradientOp`.
        max_iterations
            Maximum number of conjugate gradient iterations.
        """
        super().__init__()
        weight = torch.as_tensor(initial_regularization_weight)
        if weight.ndim != 0:
            raise ValueError('Regularization weight must be a scalar')
        if weight.item() <= 0:
            raise ValueError('Regularization weight must be positive')
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.log_weight = Parameter(weight.log())

    @overload
    def __call__(
        self,
        image: torch.Tensor,
        data: KData,
        fourier_op: LinearOperator | None = None,
        csm: torch.Tensor | CsmData | None = None,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        image: torch.Tensor,
        data: torch.Tensor,
        fourier_op: LinearOperator,
        csm: torch.Tensor | CsmData | None = None,
    ) -> torch.Tensor: ...

    def __call__(
        self,
        image: torch.Tensor,
        data: KData | torch.Tensor,
        fourier_op: LinearOperator | None = None,
        csm: torch.Tensor | CsmData | None = None,
    ) -> torch.Tensor:
        """Apply the data consistency.

        Parameters
        ----------
        image
            Current image estimate. If csm is provided, this must be a coil-combined image
            with a singleton coil dimension.
        data
            k-space data.
        fourier_op
            Fourier operator matching the k-space data. If None and data is provided as a `~mr2.data.KData` object,
            the Fourier operator is automatically created from the data.
            Gradients are calculated for `image`, `data`, `csm` and the regularization weight. Tensors inside the
            Fourier operator should not require gradients, as their gradients would be incomplete.
        csm
            Coil sensitivity maps. If provided, the result is coil-combined.

        Returns
        -------
            Updated image estimate.
        """
        return super().__call__(image, data, fourier_op, csm)

    def forward(
        self,
        image: torch.Tensor,
        data: torch.Tensor | KData,
        fourier_op: LinearOperator | None = None,
        csm: torch.Tensor | CsmData | None = None,
    ) -> torch.Tensor:
        """Apply the data consistency."""
        if fourier_op is None:
            if isinstance(data, KData):
                fourier_op = FourierOp.from_kdata(data)
            else:
                raise ValueError('Either a KData or a FourierOp is required')

        data_ = data.data if isinstance(data, KData) else data

        if isinstance(csm, CsmData):
            csm = csm.data

        def operator_factory(csm_tensor: torch.Tensor, weight: torch.Tensor, *_):
            op = fourier_op.gram
            if csm is not None:
                csm_op = SensitivityOp(csm_tensor)
                op = csm_op.H @ op @ csm_op
            op = op + weight
            return op

        def rhs_factory(_csm: torch.Tensor, weight: torch.Tensor, zero_filled: torch.Tensor, image: torch.Tensor):
            return (zero_filled + weight * image,)

        (zero_filled,) = fourier_op.adjoint(data_)
        if csm is not None:
            (zero_filled,) = SensitivityOp(csm).adjoint(zero_filled)

        initial_value, _ = torch.broadcast_tensors(image.detach(), zero_filled)
        cg_op = ConjugateGradientOp(
            operator_factory=operator_factory,
            rhs_factory=rhs_factory,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
        )
        (result,) = cg_op(
            csm if csm is not None else torch.tensor(()),
            self.log_weight.exp(),
            zero_filled,
            image,
            initial_value=(initial_value.to(torch.result_type(image, zero_filled)),),
        )
        return result
