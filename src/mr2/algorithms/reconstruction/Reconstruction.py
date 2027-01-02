"""Reconstruction module."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from typing_extensions import Self

from mr2.algorithms.prewhiten_kspace import prewhiten_kspace
from mr2.data.CsmData import CsmData
from mr2.data.DcfData import DcfData
from mr2.data.IData import IData
from mr2.data.KData import KData
from mr2.data.KNoise import KNoise
from mr2.operators.DensityCompensationOp import DensityCompensationOp
from mr2.operators.FourierOp import FourierOp
from mr2.operators.LinearOperator import LinearOperator
from mr2.operators.SensitivityOp import SensitivityOp
from mr2.utils.TensorAttributeMixin import TensorAttributeMixin


@dataclass(frozen=True, slots=True)
class ReconstructionProgress:
    """Immutable scalar progress event for reconstruction setup and execution."""

    stage: str
    """Name of the reconstruction stage."""

    completed: int
    """Number of completed steps in the stage."""

    total: int | None = None
    """Expected total steps in the stage, or `None` if unknown."""

    done: bool = False
    """Whether the host finished the stage, possibly before reaching the total. This does not synchronize CUDA."""

    def __str__(self) -> str:
        """Format one line for use with ``progress=print``."""
        count = str(self.completed) if self.total is None else f'{self.completed}/{self.total}'
        suffix = ' (done)' if self.done else ''
        return f'{self.stage} {count}{suffix}'


class Reconstruction(TensorAttributeMixin, torch.nn.Module, ABC):
    """A Reconstruction."""

    dcf_op: DensityCompensationOp | None
    """Density Compensation Operator."""

    dcf_method: Literal['voronoi', 'pipe'] | None = 'voronoi'
    """Method used to calculate the density compensation from a trajectory. If `None`, no compensation is performed."""

    csm_op: SensitivityOp | None
    """Coil Sensitivity Operator."""

    noise: KNoise | None
    """Noise Data used for prewhitening."""

    fourier_op: LinearOperator
    """Fourier Operator."""

    progress: Callable[[ReconstructionProgress], object] | None = print
    """Optional callback receiving `ReconstructionProgress` events during setup and execution."""

    def __init__(self, *, progress: Callable[[ReconstructionProgress], object] | None = print) -> None:
        """Initialize the reconstruction base class.

        Parameters
        ----------
        progress
            Callback receiving `ReconstructionProgress` events during setup, recalculation and execution.
            Defaults to `print`. Pass `None` to disable progress output.
            Return values are ignored.
        """
        super().__init__()
        self.progress = progress

    def _emit_progress(
        self,
        stage: str,
        completed: int,
        total: int | None = None,
        *,
        done: bool = False,
    ) -> None:
        """Emit a progress event if a progress callback is configured."""
        if self.progress is not None:
            self.progress(ReconstructionProgress(stage=stage, completed=completed, total=total, done=done))

    @contextmanager
    def _progress_stage(self, stage: str) -> Iterator[None]:
        """Emit start and completion progress events around a single-step stage."""
        self._emit_progress(stage, 0, 1)
        yield
        self._emit_progress(stage, 1, 1, done=True)

    @contextmanager
    def _iterative_progress(self, stage: str, total: int) -> Iterator[Callable[[int], None] | None]:
        """Track progress of an iterative stage with a known step budget."""
        if self.progress is None:
            yield None
            return
        budget = max(0, total)
        completed = 0
        if budget > 0:
            self._emit_progress(stage, 0, budget, done=False)

        def report(step: int) -> None:
            nonlocal completed
            completed = step
            if step < budget:
                self._emit_progress(stage, step, budget)

        yield report
        self._emit_progress(stage, completed, budget, done=True)

    @abstractmethod
    def forward(self, kdata: KData) -> IData:
        """Apply the reconstruction."""

    # Required for type hinting
    def __call__(self, kdata: KData) -> IData:
        """Apply the reconstruction."""
        return super().__call__(kdata)

    def recalculate_fourierop(self, kdata: KData) -> Self:
        """Update (in place) the Fourier Operator, e.g. for a new trajectory.

        Also recalculates the DCF.

        Parameters
        ----------
        kdata
            k-space data to determine trajectory and recon/encoding matrix from.
        """
        with self._progress_stage('fourier_op'):
            self.fourier_op = FourierOp.from_kdata(kdata)
        return self.recalculate_dcf(kdata)

    def recalculate_dcf(self, kdata: KData) -> Self:
        """Update (in place) the density compensation, e.g. for a new trajectory.

        Uses the method selected in `dcf_method`.

        Parameters
        ----------
        kdata
            k-space data to determine trajectory and encoding matrix from.
        """
        match self.dcf_method:
            case 'voronoi':
                with self._progress_stage('dcf'):
                    self.dcf_op = DcfData.from_traj_voronoi(kdata.traj).as_operator()
            case 'pipe':
                with self._progress_stage('dcf'):
                    self.dcf_op = DcfData.from_traj_pipe(kdata.traj, kdata.header.encoding_matrix).as_operator()
            case None:
                self.dcf_op = None
            case _:
                raise ValueError(f'Unknown density compensation method {self.dcf_method}.')
        return self

    def recalculate_csm(
        self,
        kdata: KData,
        csm_calculation: Callable[[IData], CsmData] = CsmData.from_idata_walsh,
        noise: KNoise | Literal[False] | None = None,
    ) -> Self:
        """Update (in place) the CSM from KData.

        Performs a direct reconstruction without coil combination
        and estimates coil sensitivity maps from the result.

        Parameters
        ----------
        kdata
            k-space data used for adjoint reconstruction (including DCF-weighting if available), which is then used for
            CSM estimation.
        csm_calculation
            Function to calculate csm expecting idata as input and returning csmdata. For examples have a look at the
            `~mr2.data.CsmData`.
        noise
            Noise measurement for prewhitening.
            If `None`, `self.noise` (if previously set) is used.
            If `False`, no prewhitening is performed even if `self.noise` is set.
            Use this if the `kdata` is already prewhitened.
        """
        with self._progress_stage('csm'):
            image = self.direct_reconstruction(kdata, csm=False, noise=noise)
            self.csm_op = csm_calculation(image).as_operator()
        return self

    def direct_reconstruction(
        self,
        kdata: KData,
        *,
        csm: CsmData | Literal[False] | None = None,
        noise: KNoise | Literal[False] | None = None,
    ) -> IData:
        """Direct reconstruction of the MR acquisition.

        Here we use :math:`S^H F^H W` to calculate the image data using
        the coil sensitivity operator :math:`S`,
        the Fourier operator :math:`F`,
        and the density compensation operator :math:`W`.

        Parameters
        ----------
        kdata
            k-space data
        csm
            Coil sensitivity maps used for coil combination.
            If `None`, ``self.csm_op`` is used.
            If `False`, no coil combination is performed.
        noise
            Noise measurement for prewhitening.
            If `None`, ``self.noise`` is used.
            If `False`, no prewhitening is performed.

        Returns
        -------
            image data
        """
        if noise is None:
            noise_data = self.noise
        elif noise is False:
            noise_data = None
        else:
            noise_data = noise
        if noise_data is not None:
            kdata = prewhiten_kspace(kdata, noise_data)

        operator = self.fourier_op

        if csm is None:
            if self.csm_op is not None:
                operator = operator @ self.csm_op
        elif csm:
            operator = operator @ csm.as_operator()

        if self.dcf_op is not None:
            operator = self.dcf_op @ operator

        (img_tensor,) = operator.H(kdata.data)
        img = IData.from_tensor_and_kheader(img_tensor, kdata.header)
        return img
