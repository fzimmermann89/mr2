"""Density compensation data (DcfData) class."""

from collections.abc import Callable, Sequence
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from einops import rearrange
from typing_extensions import Self

from mr2.algorithms.dcf._trajectory import _trajectory_groups
from mr2.algorithms.dcf.dcf_pipe import dcf_pipe
from mr2.algorithms.dcf.dcf_voronoi import dcf_1d, dcf_2d3d_voronoi
from mr2.data.bart import BART_NONCARTESIAN_DIMS, from_bart_layout, is_bart_file, read_bart, to_bart_layout, write_bart
from mr2.data.Dataclass import Dataclass
from mr2.data.enums import BartDimension
from mr2.data.KTrajectory import KTrajectory
from mr2.data.SpatialDimension import SpatialDimension
from mr2.utils import reduce_repeat, smap
from mr2.utils.typing import FileOrPath

if TYPE_CHECKING:
    from mr2.operators.DensityCompensationOp import DensityCompensationOp


def _separable_dcf(
    traj: KTrajectory, dcf_function: Callable[[torch.Tensor, tuple[int, ...]], torch.Tensor]
) -> torch.Tensor:
    """Calculate the density compensation as a product over independent directions.

    In a stack of stars, for example, the partitions along kz are independent of the spokes in the (ky, kx) plane.

    Samples at different points of a Cartesian grid do not overlap. Thus, Cartesian directions only need
    a compensation for repeated samples, also if they are undersampled. For all other directions, `dcf_function` is
    called with the positions `(directions, k2, k1, k0)` and the indices of the directions in (kz, ky, kx).
    """

    def single_dcf(positions: torch.Tensor) -> torch.Tensor:
        ks = [reduce_repeat(k, tol=0) for k in positions]
        dcf = positions.new_ones(1, 1, 1)
        for directions in _trajectory_groups(ks):
            k = torch.stack(torch.broadcast_tensors(*(ks[i] for i in directions)))
            shifted = k - k.amin((-3, -2, -1), keepdim=True)
            grid = shifted.round()
            if shifted.allclose(grid, rtol=0, atol=2 * traj.grid_detection_tolerance):
                _, inverse, repeats = grid.flatten(1).unique(dim=1, return_inverse=True, return_counts=True)
                dcf = dcf / repeats[inverse].reshape(k.shape[1:])
            else:
                dcf = dcf * dcf_function(k, directions)
        # Axes along which no direction changes are repeats of the same samples
        n_repeats = positions[0].numel() / torch.broadcast_shapes(*(k.shape for k in ks)).numel()
        return (dcf / n_repeats).expand(positions.shape[1:])

    return smap(single_dcf, traj.as_tensor(stack_dim=-4).detach(), 4)


class DcfData(Dataclass):
    """Density compensation data (DcfData) class."""

    data: torch.Tensor
    """Density compensation values. Shape `(... other, coils, k2, k1, k0)`"""

    @classmethod
    def from_traj_voronoi(cls, traj: KTrajectory) -> Self:
        """Calculate dcf using voronoi approach for 2D or 3D trajectories.

        Cartesian directions only compensate for repeated samples, also if they are undersampled.

        Parameters
        ----------
        traj
            Trajectory to calculate the density compensation for. Can be broadcasted or dense.
        """

        def voronoi(k: torch.Tensor, _: tuple[int, ...]) -> torch.Tensor:
            if len(k) == 1:
                return dcf_1d(k[0])
            else:
                return dcf_2d3d_voronoi(k)

        return cls(data=_separable_dcf(traj, voronoi))

    @classmethod
    def from_traj_pipe(
        cls,
        traj: KTrajectory,
        encoding_matrix: SpatialDimension[int],
        n_iterations: int = 10,
        oversampling: float = 2.0,
    ) -> Self:
        """Calculate gridding-based Pipe density compensation.

        Parameters
        ----------
        traj
            Trajectory in encoded-grid units. Dense and broadcast layouts are
            supported. Leading dimensions describe independent geometries; the
            coil dimension must be singleton. Weights broadcast over data coils.
        encoding_matrix
            Encoded matrix sizes in z, y, x. Constant coordinate directions are
            ignored. Independent sample dimensions are handled as separable
            factors. Cartesian directions only compensate for repeated samples, also if
            they are undersampled.
        n_iterations
            Number of Pipe iterations, at least one.
        oversampling
            Explicit gridding oversampling, at least one.

        Notes
        -----
        See `~mr2.algorithms.dcf.dcf_pipe` for kernel, normalization and gradient
        conventions. Singleton sample axes contribute a factor of one.
        """
        if traj.shape[-4] != 1:
            raise ValueError('Pipe DCF requires a singleton trajectory coil dimension.')
        if any(size < 1 for size in encoding_matrix.zyx):
            raise ValueError('encoding_matrix sizes must be positive.')
        if n_iterations < 1 or not isfinite(oversampling) or oversampling < 1:
            raise ValueError('n_iterations must be positive and oversampling must be finite and at least one.')
        if any(not k.isfinite().all() for k in (traj.kz, traj.ky, traj.kx)):
            raise ValueError('traj must contain finite coordinates.')

        def pipe(k: torch.Tensor, directions: tuple[int, ...]) -> torch.Tensor:
            return dcf_pipe(k, [encoding_matrix.zyx[i] for i in directions], n_iterations, oversampling)

        return cls(data=_separable_dcf(traj, pipe))

    @classmethod
    def from_file(cls, filename: FileOrPath, *, other_dims: Sequence[BartDimension] | None = None) -> Self:
        """Load density compensation data from MR2 storage or a BART file.

        BART files are expected in the non-Cartesian sample layout, see `to_bart`.
        All readouts are restored along `k1` with singleton `k2`.

        Parameters
        ----------
        filename
            Path to MR2 file or BART file (``.cfl``, ``.hdr`` or ``.ra``), or seekable binary input with MR2 data.
        other_dims
            BART dimensions that become the `other` dimensions, in this order. Only used for BART files.
            `None` uses the BART batch dimension.
        """
        if isinstance(filename, (str, PathLike)) and is_bart_file(filename):
            data = from_bart_layout(read_bart(filename), BART_NONCARTESIAN_DIMS, other_dims)
            if data.numel() and data.imag.abs().max() > 1e-6 * data.abs().max():
                raise ValueError(f'Density compensation in {filename} has a non-zero imaginary part.')
            return cls(data=data.real.unsqueeze(-3))
        if other_dims is not None:
            raise ValueError('other_dims is only supported for BART files.')
        return super().from_file(filename)

    def to_bart(
        self,
        filename: str | Path,
        *,
        other_dims: Sequence[BartDimension] | None = None,
        shape: Sequence[int] | None = None,
    ) -> None:
        """Save density compensation data as BART array.

        Uses the BART layout of non-Cartesian k-space samples, as written by `KData.to_bart`:
        `k0` is stored in `PHS1`, the readouts `(k2 k1)` in `PHS2` and coils in `COIL`.
        Singleton dimensions are kept and are broadcast by BART.
        The values are saved unchanged, i.e., without any normalization.
        ``bart pics -p`` applies its weights inside the data consistency term, so the DCF-weighted
        least squares problem of MR2 corresponds to the square root of the DCF, e.g. ``bart spow 0.5 dcf weights``.

        Parameters
        ----------
        filename
            A ``.cfl`` or ``.hdr`` suffix writes a ``.hdr``/``.cfl`` pair, a ``.ra`` suffix writes a single file.
        other_dims
            BART dimensions of the `other` dimensions, in tensor order. Should match the k-space data.
            `None` flattens all `other` dimensions into `BartDimension.BATCH`.
        shape
            Shape of the k-space data, e.g. ``kdata.shape``. If given, broadcast dimensions except coils
            are expanded to it, so readouts and `other` dimensions are flattened in the same way as the k-space data.
            Required if the DCF is broadcast along only some of the dimensions that are flattened together.
        """
        data = self.data
        if shape is not None:
            data = data.broadcast_to((*shape[:-4], data.shape[-4], *shape[-3:]))
        data = rearrange(data, '... coils k2 k1 k0 -> ... coils (k2 k1) k0')
        write_bart(filename, to_bart_layout(data, BART_NONCARTESIAN_DIMS, other_dims))

    def as_operator(self) -> 'DensityCompensationOp':
        """Create a density compensation operator using a copy of the DCF."""
        from mr2.operators.DensityCompensationOp import DensityCompensationOp

        return DensityCompensationOp(self.data.clone())
