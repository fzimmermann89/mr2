"""Direct Reconstruction by Adjoint Fourier Transform."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal

import torch

from mr2.algorithms.optimizers.cg import CGStatus
from mr2.algorithms.optimizers.pdhg import PDHGStatus
from mr2.algorithms.reconstruction.Reconstruction import Reconstruction, ReconstructionProgress
from mr2.data.CsmData import CsmData
from mr2.data.DcfData import DcfData
from mr2.data.IData import IData
from mr2.data.KData import KData
from mr2.data.KNoise import KNoise
from mr2.operators.DensityCompensationOp import DensityCompensationOp
from mr2.operators.FourierOp import FourierOp
from mr2.operators.LinearOperator import LinearOperator
from mr2.operators.SensitivityOp import SensitivityOp


class DirectReconstruction(Reconstruction):
    """Direct Reconstruction by Adjoint Fourier Transform."""

    def __init__(
        self,
        kdata: KData | None = None,
        fourier_op: LinearOperator | None = None,
        csm: Callable[[IData], CsmData] | CsmData | SensitivityOp | None = CsmData.from_idata_walsh,
        noise: KNoise | None = None,
        dcf: DcfData | DensityCompensationOp | Literal['voronoi', 'pipe'] | None = 'voronoi',
        *,
        progress: Callable[[ReconstructionProgress], object] | None = print,
    ):
        """Initialize DirectReconstruction.

        A direct reconstruction uses the adjoint of the acquisition operator and a
        density compensation to obtain the complex valued images from k-space data.

        If csm is not set to `None`, a single coil combined image will reconstructed.
        The method for estimating sensitivity maps can be adjusted using the `csm` argument.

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
            using the callable. For this, `kdata` needs also to be provided.
            For examples have a look at the `~mr2.data.CsmData` class e.g. `~mr2.data.CsmData.from_idata_walsh`
            or `~mr2.data.CsmData.from_idata_inati`.
            If `noise` is given, provided sensitivity maps have to describe the prewhitened data.
        noise
            Noise used for prewhitening. If `None`, no prewhitening is performed
        dcf
            K-space sampling density compensation. If ``'voronoi'`` or ``'pipe'``, it is calculated from the trajectory
            of `kdata` with the respective method, see `~mr2.data.DcfData`. If `None`, no compensation is performed.
        progress
            Callback receiving `ReconstructionProgress` events during setup, recalculation and execution.
            Defaults to `print`. Pass `None` to disable progress output.

        Raises
        ------
        `ValueError`
            If the `kdata` and `fourier_op` are `None` or if `csm` is a `Callable` but `kdata` is None.
        """
        super().__init__(progress=progress)
        if fourier_op is None:
            if kdata is None:
                raise ValueError('Either kdata or fourier_op needs to be defined.')
            with self._progress_stage('fourier_op'):
                self.fourier_op = FourierOp.from_kdata(kdata)
        else:
            self.fourier_op = fourier_op

        self.dcf_op = None
        if dcf is None or isinstance(dcf, str):
            self.dcf_method = dcf
            if kdata is not None:
                self.recalculate_dcf(kdata)
        elif isinstance(dcf, DcfData):
            self.dcf_op = dcf.as_operator()
        else:
            self.dcf_op = dcf

        self.noise = noise

        if csm is None or isinstance(csm, CsmData | SensitivityOp):
            self.csm_op = csm.as_operator() if isinstance(csm, CsmData) else csm
        else:
            if kdata is None:
                raise ValueError('kdata needs to be defined to calculate the sensitivity maps.')
            self.recalculate_csm(kdata, csm)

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
        with self._progress_stage('direct'):
            return self.direct_reconstruction(kdata)

    @staticmethod
    def _cg_callback(report: Callable[[int], None] | None) -> Callable[[CGStatus], None] | None:
        """Adapt CG's zero-based iteration index to a completed step count."""
        if report is None:
            return None
        return lambda status: report(status.iteration_number + 1)

    @contextmanager
    def _pdhg_progress(
        self, total: int, callback: Callable[[PDHGStatus], bool | None] | None = None
    ) -> Iterator[Callable[[PDHGStatus], bool | None] | None]:
        """Report PDHG updates while preserving the optimizer callback's stopping behavior."""
        with self._iterative_progress('pdhg', total) as report:
            if report is None:
                yield callback
                return

            completed = 0
            stopped = False

            def observe(status: PDHGStatus) -> bool | None:
                nonlocal completed, stopped
                completed = status.iteration_number + 1
                report(completed)
                result = callback(status) if callback is not None else None
                stopped = result is False
                return result

            yield observe
            # PDHG returns the converged update before calling its callback.
            if not stopped and completed < total:
                report(completed + 1)

    def _iterative_initial_value(
        self, acquisition_model: LinearOperator, data: torch.Tensor, right_hand_side: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return an initial image estimate for iterative reconstruction.

        If density compensation is available, use the scaled density-compensated adjoint reconstruction. Otherwise,
        return zeros with the image shape expected by the iterative solver.
        """
        if self.dcf_op is None:
            if right_hand_side is None:
                (right_hand_side,) = acquisition_model.H(data)
            return torch.zeros_like(right_hand_side)

        (u,) = (acquisition_model.H @ self.dcf_op)(data)
        # Minimize the density-weighted data error of scale * u: scale = <u, u> / <Au, W Au>, as u = A^H W y
        (k,) = acquisition_model(u)
        (weighted_k,) = self.dcf_op(k)
        numerator = u.abs().square().sum((-3, -2, -1), keepdim=True)
        denominator = (k.conj() * weighted_k).real.sum((-3, -2, -1), keepdim=True)
        if u.shape[-4] == 1:  # coil-combined image
            denominator = denominator.sum(-4, keepdim=True)
        return numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny) * u
