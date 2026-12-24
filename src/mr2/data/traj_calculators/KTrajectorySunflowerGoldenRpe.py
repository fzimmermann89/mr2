"""Radial phase encoding (RPE) trajectory class with sunflower pattern."""

from dataclasses import dataclass

import torch

from mr2.data.KTrajectory import KTrajectory
from mr2.data.traj_calculators.KTrajectoryCalculator import KTrajectoryCalculator
from mr2.utils.reshape import unsqueeze_tensors_left

GOLDEN_RATIO = 0.5 * (5**0.5 + 1)


@dataclass
class KTrajectorySunflowerGoldenRpe(KTrajectoryCalculator):
    """Radial phase encoding trajectory with a sunflower pattern."""

    angle: float = torch.pi * 0.618034
    """Angle in rad between two radial phase encoding lines."""

    def _apply_sunflower_shift_between_rpe_lines(
        self,
        radial: torch.Tensor,
        angles: torch.Tensor,
    ) -> torch.Tensor:
        """Shift radial phase encoding lines relative to each other.

        The shifts are applied to create a sunflower pattern of k-space points in the ky-kz phase encoding plane.

        Parameters
        ----------
        radial
            position along radial direction
        angles
            angle of spokes

        Returns
        -------
            shifted radial positions
        """
        _, shift_idx = torch.unique(angles, return_inverse=True)
        shift = (shift_idx * GOLDEN_RATIO) % 1 - 0.5
        return radial + shift

    def __call__(
        self,
        *,
        n_k0: int,
        k0_center: int | torch.Tensor,
        k1_idx: torch.Tensor,
        k1_center: int | torch.Tensor,
        k2_idx: torch.Tensor,
        reversed_readout_mask: torch.Tensor | None = None,
        **_,
    ) -> KTrajectory:
        """Calculate radial phase encoding trajectory for given header information.

        Parameters
        ----------
        n_k0
            number of samples in k0
        k0_center
            position of k-space center in k0
        k1_idx
            indices of k1 (radial)
        k1_center
            position of k-space center in k1
        k2_idx
            indices of k2 (angle)
        reversed_readout_mask
            boolean tensor indicating reversed readout

        Returns
        -------
            radial phase encoding trajectory for given KHeader
        """
        angles = (k2_idx * self.angle) % torch.pi

        radial = (k1_idx - k1_center).to(torch.float32)
        radial = self._apply_sunflower_shift_between_rpe_lines(radial, angles)
        # Asymmetric k-space point is used to obtain a self-navigator signal, thus should be in k-space center
        radial[(k1_idx == 0).broadcast_to(radial.shape)] = 0

        kz = radial * torch.sin(angles)
        ky = radial * torch.cos(angles)
        kx = self._readout(n_k0, k0_center, reversed_readout_mask=reversed_readout_mask)
        kz, ky, kx = unsqueeze_tensors_left(kz, ky, kx, ndim=5)

        return KTrajectory(kz, ky, kx)
