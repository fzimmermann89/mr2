"""2D radial trajectory class."""

from dataclasses import dataclass

import torch

from mr2.data.KTrajectory import KTrajectory
from mr2.data.traj_calculators.KTrajectoryCalculator import KTrajectoryCalculator
from mr2.utils.reshape import unsqueeze_tensors_left


@dataclass
class KTrajectoryRadial2D(KTrajectoryCalculator):
    """Radial 2D trajectory."""

    angle: float = torch.pi * 0.618034
    """Angle in rad between two radial lines."""

    def __call__(
        self,
        *,
        n_k0: int,
        k0_center: int | torch.Tensor,
        k1_idx: torch.Tensor,
        reversed_readout_mask: torch.Tensor | None = None,
        **_,
    ) -> KTrajectory:
        """Calculate radial 2D trajectory for given header information.

        Parameters
        ----------
        n_k0
            number of samples in k0 (radial readout)
        k0_center
            position of k-space center in k0
        k1_idx
            indices of k1 (angle)
        reversed_readout_mask
            boolean tensor indicating reversed readout

        Returns
        -------
            radial 2D trajectory for given KHeader
        """
        radial = self._readout(n_k0=n_k0, k0_center=k0_center, reversed_readout_mask=reversed_readout_mask)
        angle = k1_idx * self.angle
        kx = radial * torch.cos(angle)
        ky = radial * torch.sin(angle)
        kz = torch.zeros(1)
        kz, ky, kx = unsqueeze_tensors_left(kz, ky, kx, ndim=5)
        return KTrajectory(kz, ky, kx)
