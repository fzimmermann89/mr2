"""Regularized Iterative SENSE Reconstruction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch

from mr2.algorithms.optimizers.cg import cg
from mr2.algorithms.prewhiten_kspace import prewhiten_kspace
from mr2.algorithms.reconstruction.DirectReconstruction import DirectReconstruction
from mr2.algorithms.reconstruction.Reconstruction import ReconstructionProgress
from mr2.data.CsmData import CsmData
from mr2.data.DcfData import DcfData
from mr2.data.IData import IData
from mr2.data.KData import KData
from mr2.data.KNoise import KNoise
from mr2.operators.DensityCompensationOp import DensityCompensationOp
from mr2.operators.IdentityOp import IdentityOp
from mr2.operators.LinearOperator import LinearOperator
from mr2.operators.SensitivityOp import SensitivityOp


class RegularizedIterativeSENSEReconstruction(DirectReconstruction):
    r"""Regularized iterative SENSE reconstruction.

    This algorithm solves the problem :math:`\min_{x} ||Ax - y||_2^2 + \lambda||Bx - x_{reg}||_2^2`
    by using a conjugate gradient algorithm to solve
    :math:`H x = b` with :math:`H = A^H A + \lambda B^H B` and :math:`b = A^H y + \lambda B^H x_{reg}` where :math:`A`
    is the acquisition model (coil sensitivity maps, Fourier operator, k-space sampling), :math:`y` is the acquired
    k-space data, :math:`\lambda` is the regularization strength, and :math:`x_{reg}` is the target with the same shape
    as :math:`Bx`. :math:`B` is a linear operator applied to :math:`x`.

    For ``regularization_weight=0``, this reduces to the unregularized iterative SENSE problem
    :math:`\min_{x} ||Ax - y||_2^2` [PRU2001]_.

    Note: In [PRU2001]_ , a k-space weighting of the loss is used and a k-space filter is applied as a final step to
    null all k-space values outside the k-space coverage. This is not done here.

    .. [PRU2001] Pruessmann K, Weiger M, Boernert P, and Boesiger P (2001), Advances in sensitivity encoding with
       arbitrary k-space trajectories. MRI 46, 638-651. https://doi.org/10.1002/mrm.1241
    """

    n_iterations: int
    """Number of CG iterations."""

    regularization_data: torch.Tensor | None
    r"""Regularization target :math:`x_{\mathrm{reg}}`. `None` means a zero target."""

    regularization_weight: torch.Tensor
    r"""Strength of the regularization :math:`\lambda`."""

    regularization_op: LinearOperator
    """Linear operator :math:`B` applied to the current estimate in the regularization term."""

    def __init__(
        self,
        kdata: KData | None = None,
        fourier_op: LinearOperator | None = None,
        csm: Callable | CsmData | SensitivityOp | None = CsmData.from_idata_walsh,
        noise: KNoise | None = None,
        dcf: DcfData | DensityCompensationOp | Literal['voronoi', 'pipe'] | None = 'pipe',
        *,
        n_iterations: int = 5,
        regularization_data: float | torch.Tensor | None = None,
        regularization_weight: float | torch.Tensor = 0.0,
        regularization_op: LinearOperator | None = None,
        progress: Callable[[ReconstructionProgress], object] | None = print,
    ) -> None:
        r"""Initialize RegularizedIterativeSENSEReconstruction.

        Parameters
        ----------
        kdata
            Used to estimate the `fourier_op`, `csm` and `dcf` if these are not provided.
        fourier_op
            Instance of the `~mr2.operators.FourierOp` used for reconstruction.
            If `None`, set up based on `kdata`.
        csm
            Sensitivity maps for coil combination. If `None`, no coil combination is carried out, i.e. images for each
            coil are returned. If a `Callable` is provided, coil images are reconstructed using the adjoint of the
            `~mr2.operators.FourierOp` (including density compensation) and then sensitivity maps are calculated
            using the `Callable`. For this, `kdata` needs also to be provided.
            For examples have a look at the `mr2.data.CsmData` class e.g. `~mr2.data.CsmData.from_idata_walsh`
            or `~mr2.data.CsmData.from_idata_inati`.
        noise
            Noise used for prewhitening. If `None`, no prewhitening is performed.
        dcf
            K-space sampling density compensation. If ``'voronoi'`` or ``'pipe'``, calculated from `kdata`.
            Used for the sensitivity maps and to obtain the starting point for the CG algorithm as the scaled density
            compensated direct reconstruction [FESSLER2010]_. If `None`, the CG algorithm starts from zeros.
        n_iterations
            Number of CG iterations.
        regularization_data
            Regularization target with the output shape of :math:`B`, e.g. a reference image for the identity operator.
            With the identity operator, a scalar target is broadcast to every pixel.
            `None` means a zero target, giving the penalty :math:`\lambda ||Bx||_2^2`.
        regularization_weight
            Strength of the regularization (:math:`\lambda`).
        regularization_op
            Linear operator :math:`B` applied to the current estimate in the regularization term. If None, nothing is
            applied to the current estimate.
        progress
            Callback receiving `ReconstructionProgress` events during setup, recalculation and execution.
            Defaults to `print`. Pass `None` to disable progress output.

        References
        ----------
        .. [FESSLER2010] Fessler, J.A., Noll, D.C: Iterative Reconstruction Methods for Non-Cartesian MRI.
           https://ece-classes.usc.edu/ee591/library/Fessler-Iterative%20Reconstruction.pdf

        Raises
        ------
        `ValueError`
            If the `kdata` and `fourier_op` are `None` or if `csm` is a `Callable` but `kdata` is None.
        """
        super().__init__(kdata, fourier_op, csm, noise, dcf, progress=progress)
        self.n_iterations = n_iterations
        self.register_buffer('regularization_data', None)
        self.regularization_data = None if regularization_data is None else torch.as_tensor(regularization_data)
        self.regularization_weight = torch.as_tensor(regularization_weight)
        self.regularization_op = regularization_op if regularization_op is not None else IdentityOp()

    def forward(self, kdata: KData) -> IData:
        """Apply the reconstruction.

        Parameters
        ----------
        kdata
            k-space data to reconstruct.

        Returns
        -------
            the reconstruced image.
        """
        with self._progress_stage('initialization'):
            if self.noise is not None:
                kdata = prewhiten_kspace(kdata, self.noise)

            acquisition_model = self.fourier_op
            if self.csm_op is not None:
                acquisition_model = acquisition_model @ self.csm_op

            operator = acquisition_model.gram
            (right_hand_side,) = acquisition_model.H(kdata.data)

            if not torch.all(self.regularization_weight == 0):
                if self.regularization_weight.ndim == 0:
                    operator = operator + self.regularization_weight * self.regularization_op.gram
                else:
                    weighted_regularization_op = self.regularization_weight * self.regularization_op
                    operator = operator + self.regularization_op.H @ weighted_regularization_op
                if self.regularization_data is not None:
                    (prior,) = self.regularization_op.H(self.regularization_weight * self.regularization_data)
                    right_hand_side = right_hand_side + prior

            initial_value = self._iterative_initial_value(acquisition_model, kdata.data, right_hand_side)

        with self._iterative_progress('cg', self.n_iterations) as on_iteration:
            (img_tensor,) = cg(
                operator,
                right_hand_side,
                initial_value=initial_value,
                max_iterations=self.n_iterations,
                tolerance=0,  # run for a fixed number of iterations
                callback=self._cg_callback(on_iteration),
            )
        img = IData.from_tensor_and_kheader(img_tensor, kdata.header)
        return img
