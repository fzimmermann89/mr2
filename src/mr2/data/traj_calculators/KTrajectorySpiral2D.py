"""Spiral trajectory calculator."""

from dataclasses import dataclass

import torch

from mr2.data.KTrajectory import KTrajectory
from mr2.data.SpatialDimension import SpatialDimension
from mr2.data.traj_calculators.KTrajectoryCalculator import KTrajectoryCalculator
from mr2.utils.reshape import unsqueeze_left
from mr2.utils.unit_conversion import GYROMAGNETIC_RATIO_PROTON


@dataclass
class KTrajectorySpiral2D(KTrajectoryCalculator):
    """A spiral variable density trajectory.

    Implements the spiral trajectory calculation as described in [KIM2003]_.

    References
    ----------
    .. [KIM2003] Kim, D.-h., Adalsteinsson, E. and Spielman, D.M. (2003), Simple analytic variable density spiral
       design. Magn. Reson. Med., 50: 214-219. https://doi.org/10.1002/mrm.10493
    """

    fov: SpatialDimension | float = 0.5
    """Field of view [m]. Has to be square."""

    angle: float = 2.39996
    """Angle between interleaves [rad]. Usually set to 2pi/n_interleaves or golden angle (default)."""

    acceleration_per_interleave: float = 20.0
    """Acceleration per interleave.

    Overall acceleration is (acceleration_per_interleave/n_interleaves), where n_interleaves is determined by k1_idx.
    """

    density_factor: float = 1.0
    """Density factor alpha. 1.0 is constant density, values > 1.0 sample more densely at the center."""

    gamma: float = GYROMAGNETIC_RATIO_PROTON
    """Gyromagnetic ratio [Hz/T]."""

    max_gradient: float = 0.1
    """Maximum gradient amplitude [T/m]."""

    max_slewrate: float = 100
    """Maximum slew rate [T/m/s]."""

    def __post_init__(self) -> None:
        """Check the parameters and use a single value for the field of view."""
        if isinstance(self.fov, SpatialDimension):
            if self.fov.x != self.fov.y:
                raise ValueError('Only square FOV is supported.')
            self.fov = float(self.fov.x)
        if self.fov <= 0:
            raise ValueError('FOV must be positive.')
        if self.acceleration_per_interleave <= 0:
            raise ValueError('Acceleration per interleave must be positive.')
        if self.max_gradient * self.gamma <= 0:
            raise ValueError('Max gradient must be positive.')
        if self.max_slewrate * self.gamma <= 0:
            raise ValueError('Max slew rate must be positive.')
        if self.density_factor <= 0:
            raise ValueError('Density factor alpha must be positive.')

    def __call__(
        self,
        *,
        n_k0: int,
        k1_idx: torch.Tensor,
        encoding_matrix: SpatialDimension,
        **_,
    ) -> KTrajectory:
        """
        Calculate the spiral trajectory.

        Parameters
        ----------
        n_k0
            Number of samples along a spiral interleave.
        k1_idx
            Integer index of the interleaves
        encoding_matrix
            Dimensions of the encoding matrix.
            Only square matrices are supported.

        Returns
        -------
            Spiral Trajectory
        """
        if encoding_matrix.x != encoding_matrix.y:
            raise ValueError('Only square encoding matrices are supported.')
        if encoding_matrix.z != 1:
            raise ValueError('Only 2D trajectories are supported.')

        max_gradient_gamma = self.max_gradient * self.gamma
        max_slewrate_gamma = self.max_slewrate * self.gamma

        lam = 0.5 * (encoding_matrix.x / self.fov)  # description after eq. 1
        n_turns = 1 / (
            1 - (1 - (2 * self.acceleration_per_interleave) / encoding_matrix.x) ** (1 / self.density_factor)
        )  # eq. 10
        max_angle = 2 * torch.pi * n_turns
        end_time_amplitude = (lam * max_angle) / (max_gradient_gamma * (self.density_factor + 1))  # eq. 5, Tea
        end_time_slew = (lam / max_slewrate_gamma) ** 0.5 * max_angle / (self.density_factor / 2 + 1)  # eq. 8, Tes

        transition_time_slew_to_amplitude = (
            end_time_slew ** ((self.density_factor + 1) / (self.density_factor / 2 + 1))
            * (self.density_factor / 2 + 1)
            / end_time_amplitude
            / (self.density_factor + 1)
        ) ** (1 + 2 / self.density_factor)  # eq. 9, Ts2a

        has_amplitude_phase = transition_time_slew_to_amplitude < end_time_slew
        if has_amplitude_phase:
            # The time in eq. 11 starts at zero for both phases. The amplitude phase is delayed to get a continuous tau.
            tau_transition = (transition_time_slew_to_amplitude / end_time_slew) ** (1 / (self.density_factor / 2 + 1))
            delay = transition_time_slew_to_amplitude - end_time_amplitude * tau_transition ** (self.density_factor + 1)
            end_time = end_time_amplitude + delay
        else:
            end_time = end_time_slew

        def tau(t: torch.Tensor) -> torch.Tensor:
            """Convert to normalized time."""
            # eq. 11
            slew_phase = (t / end_time_slew) ** (1 / (self.density_factor / 2 + 1))
            if not has_amplitude_phase:
                return slew_phase
            amplitude_phase = ((t - delay).clamp_min(0) / end_time_amplitude) ** (1 / (self.density_factor + 1))
            return torch.where(t <= transition_time_slew_to_amplitude, slew_phase, amplitude_phase)

        t = torch.linspace(0, end_time, n_k0)
        tau_t = tau(t)
        k = lam * tau_t**self.density_factor * torch.exp(1j * max_angle * tau_t)  # eq. 2
        phase_rotation = torch.exp(1j * self.angle * k1_idx)
        k = k[None, :] * phase_rotation
        k = k * self.fov  # convert from 1/m to the grid units of KTrajectory
        k = unsqueeze_left(k, 5 - k.ndim)
        trajectory = KTrajectory(kx=k.real, ky=k.imag, kz=torch.zeros_like(k.real))
        return trajectory
