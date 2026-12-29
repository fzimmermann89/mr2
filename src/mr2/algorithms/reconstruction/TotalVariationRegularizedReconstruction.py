"""Total Variation (TV)-Regularized Reconstruction using PDHG."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import torch

from mr2.algorithms.optimizers.cg import cg
from mr2.algorithms.optimizers.pdhg import pdhg
from mr2.algorithms.prewhiten_kspace import prewhiten_kspace
from mr2.algorithms.reconstruction.DirectReconstruction import DirectReconstruction
from mr2.algorithms.total_variation import total_variation
from mr2.data.CsmData import CsmData
from mr2.data.DcfData import DcfData
from mr2.data.IData import IData
from mr2.data.KData import KData
from mr2.data.KNoise import KNoise
from mr2.operators.DensityCompensationOp import DensityCompensationOp
from mr2.operators.functionals import L2NormSquared
from mr2.operators.LinearOperator import LinearOperator
from mr2.operators.SensitivityOp import SensitivityOp


class TotalVariationRegularizedReconstruction(DirectReconstruction):
    r"""TV-regularized reconstruction.

    This algorithm solves the problem :math:`min_x ||Ax - y||_2^2 + \sum_i l_i ||\nabla_i x||_{2,1}`
    by using the PDHG-algorithm. :math:`A` is the acquisition model (coil sensitivity maps, Fourier operator,
    k-space sampling), :math:`y` is the acquired k-space data, :math:`l_i` are the strengths of the regularization
    terms and :math:`\nabla_i` is the finite difference operator applied to :math:`x` along the dimensions of term
    :math:`i`. The norm :math:`||\cdot||_{2,1}` is the sum over all voxels of the magnitude of the complex
    gradient vector. A term with several dimensions is isotropic: it does not favor edges along the axes.
    """

    max_iterations: int
    """Maximum number of PDHG iterations."""

    tolerance: float
    """Tolerance of PDHG for relative change of the primal solution."""

    initialization_iterations: int
    """Number of CG iterations used to initialize PDHG."""

    regularization_dim: Sequence[int | Sequence[int]]
    """Dimensions of each regularization term :math:`i`."""

    regularization_weight: torch.Tensor
    """Strengths of the regularization terms :math:`l_i`."""

    def __init__(
        self,
        kdata: KData | None = None,
        fourier_op: LinearOperator | None = None,
        csm: Callable | CsmData | SensitivityOp | None = CsmData.from_idata_walsh,
        noise: KNoise | None = None,
        dcf: DcfData | DensityCompensationOp | Literal['voronoi', 'pipe'] | None = 'pipe',
        *,
        max_iterations: int = 100,
        tolerance: float = 0,
        initialization_iterations: int = 5,
        regularization_dim: Sequence[int | Sequence[int]],
        regularization_weight: float | Sequence[float] | Sequence[torch.Tensor],
    ) -> None:
        """Initialize TotalVariationRegularizedReconstruction.

        Parameters
        ----------
        kdata
            Used to estimate the `fourier_op`, `csm` and `dcf` if these are not provided.
        fourier_op
            Instance of the `~mr2.operators.FourierOp` used for reconstruction. If `None`, set up based on `kdata`.
        csm
            Sensitivity maps for coil combination. If `None`, no coil combination is carried out, i.e. images for each
            coil are returned. If a `Callable` is provided, coil images are reconstructed using the adjoint of the
            `~mr2.operators.FourierOp` (including density compensation) and then sensitivity maps are calculated
            using the `Callable`. For this, `kdata` needs also to be provided.
            For examples have a look at the `mr2.data.CsmData` class e.g. `~mr2.data.CsmData.from_idata_walsh`
            or `~mr2.data.CsmData.from_idata_inati`.
        noise
            KNoise used for prewhitening. If `None`, no prewhitening is performed
        dcf
            K-space sampling density compensation. If ``'voronoi'`` or ``'pipe'``, calculated from `kdata`.
            Only used for the sensitivity maps and to calculate a starting estimate for PDHG.
            If `None`, no compensation is performed and PDHG starts from zeros.
        max_iterations
            Maximum number of PDHG iterations
        tolerance
            Tolerance of PDHG for relative change of the primal solution; if zero, `max_iterations` of PDHG are run.
        initialization_iterations
            Number of unregularized CG iterations used to initialize PDHG. If DCF is available, the CG is initialized
            with the scaled density compensated direct reconstruction.
        regularization_dim
            Dimensions along which the total variation regularization is applied. Each entry is one term :math:`i`:
            a single dimension, or a sequence of dimensions with isotropic regularization.
            For example, ``[(-2, -1)]`` is isotropic in-plane, ``[-2, -1]`` is anisotropic, and ``[(-2, -1), 0]``
            regularizes dimension 0 separately from the isotropic in-plane term.
        regularization_weight
            Strengths of the regularization (:math:`l_i`). If a single value is given, it is applied to all terms.
            If a sequence is given, it must have the same length as `regularization_dim`.

        Raises
        ------
        ValueError
            If the `kdata` and `fourier_op` are `None` or if `csm` is a `Callable` but `kdata` is `None`.
        ValueError
            If the length of `regularization_dim` and `regularization_weight` do not match
        """
        super().__init__(kdata, fourier_op, csm, noise, dcf)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.initialization_iterations = initialization_iterations
        self.regularization_dim = regularization_dim

        if isinstance(regularization_weight, int | float):
            regularization_weight = [regularization_weight] * len(regularization_dim)
        if len(regularization_dim) != len(regularization_weight):
            raise ValueError('Regularization dimensions and weights must have the same length')
        self.regularization_weight = torch.as_tensor(regularization_weight)

    def forward(self, kdata: KData) -> IData:
        """Apply the reconstruction.

        Parameters
        ----------
        kdata
            k-space data to reconstruct.

        Returns
        -------
            the reconstruced image.

        Raises
        ------
        ValueError
            If `regularization_dim` contains repeated values.
        """
        norms, nabla = total_variation(
            kdata.ndim, self.regularization_dim, self.regularization_weight.to(kdata.data.device)
        )

        if self.noise is not None:
            kdata = prewhiten_kspace(kdata, self.noise)

        acquisition_operator = self.fourier_op @ self.csm_op if self.csm_op is not None else self.fourier_op
        (right_hand_side,) = acquisition_operator.H(kdata.data)
        initial_value = self._iterative_initial_value(acquisition_operator, kdata.data, right_hand_side)

        (initial_value,) = cg(
            acquisition_operator.gram,
            right_hand_side,
            initial_value=initial_value,
            max_iterations=self.initialization_iterations,
            tolerance=0,
        )

        (img_tensor,) = pdhg(
            f=L2NormSquared(target=kdata.data) | norms,
            g=None,
            operator=acquisition_operator % nabla,
            initial_values=(initial_value,),
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
        )
        img = IData.from_tensor_and_kheader(img_tensor, kdata.header)
        return img
