"""K-space trajectory from .seq file class."""

from dataclasses import dataclass
from pathlib import Path

import torch
from einops import repeat

from mr2.data.KTrajectory import KTrajectory
from mr2.data.SpatialDimension import SpatialDimension
from mr2.data.traj_calculators.KTrajectoryCalculator import KTrajectoryCalculator


@dataclass
class KTrajectoryPulseq(KTrajectoryCalculator):
    """Trajectory from .seq file."""

    seq_path: str | Path
    """Absolute path to .seq file."""

    repeat_detection_tolerance: float | None = 1e-3
    """Tolerance for repeat detection when creating KTrajectory."""

    def __post_init__(self) -> None:
        """Convert the path to a string."""
        self.seq_path = str(self.seq_path)

    def __call__(
        self,
        *,
        n_k0: int,
        encoding_matrix: SpatialDimension,
        **_,
    ) -> KTrajectory:
        """Calculate trajectory from given .seq file and header information.

        Parameters
        ----------
        n_k0
            number of samples in k0
        encoding_matrix
            encoding matrix

        Returns
        -------
            trajectory of type KTrajectory
        """
        from pypulseq import Sequence

        # calculate k-space trajectory using PyPulseq
        seq = Sequence()
        seq.read(file_path=str(self.seq_path))
        k_traj_adc_numpy = seq.calculate_kspace()[0]
        k_traj_adc = torch.tensor(k_traj_adc_numpy, dtype=torch.float32)
        k_traj_reshaped = repeat(k_traj_adc, 'xyz (other k0) -> xyz other coils k2 k1 k0', coils=1, k2=1, k1=1, k0=n_k0)

        return KTrajectory.from_tensor(
            k_traj_reshaped,
            axes_order='xyz',
            scaling_matrix=encoding_matrix,
            repeat_detection_tolerance=self.repeat_detection_tolerance,
        )
