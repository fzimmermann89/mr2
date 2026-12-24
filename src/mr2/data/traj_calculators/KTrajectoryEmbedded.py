"""Trajectory stored in the decoded acquisitions."""

from collections.abc import Sequence

import ismrmrd
import torch

from mr2.data.KTrajectory import KTrajectory
from mr2.data.SpatialDimension import SpatialDimension
from mr2.utils.reshape import unsqueeze_at


class KTrajectoryEmbedded:
    """Read coordinates embedded in ISMRMRD or decoded ParaVision acquisitions.

    Explicit instances keep the stored units by default. When the trajectory
    argument is omitted for Bruker, KData normalizes before filtering.
    """

    def __init__(self, normalize: bool = False) -> None:
        """Choose whether to scale the trajectory to the encoding matrix.

        Parameters
        ----------
        normalize
            Normalize the trajectory to the encoding matrix.
        """
        self.normalize = normalize

    def __call__(self, acquisitions: Sequence[ismrmrd.Acquisition], encoding_matrix: SpatialDimension) -> KTrajectory:
        """Read coordinates from the retained acquisitions.

        Parameters
        ----------
        acquisitions
            list of ismrmrd acquisitions to read from. Needs at least one acquisition.
        encoding_matrix
            encoding matrix, used to normalize the trajectory.

        Returns
        -------
            trajectory with discarded samples removed.
        """
        traj = torch.stack(
            [torch.as_tensor(acq.traj[acq.discard_pre : -acq.discard_post or None]) for acq in acquisitions]
        ).float()

        if not traj.numel():
            raise ValueError('No trajectory information available in the acquisitions.')

        if traj.shape[-1] != 3:  # ISMRMRD can contain 2D trajectories. We enforce 3D
            zero = torch.zeros_like(traj[..., :1])
            traj = torch.cat([traj, *([zero] * (3 - traj.shape[-1]))], dim=-1)

        traj = unsqueeze_at(traj, dim=-3, n=5 - traj.ndim + 1)  # +1 due to stack dim
        scaling = encoding_matrix if self.normalize else None
        return KTrajectory.from_tensor(traj, stack_dim=-1, axes_order='xyz', scaling_matrix=scaling)
