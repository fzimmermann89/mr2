"""Tissue-fraction phantom."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from typing_extensions import Self

from mr2.data.Dataclass import Dataclass
from mr2.data.SpatialDimension import SpatialDimension


def resample_fractions(fractions: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Resample tissue fractions conservatively.

    Each output voxel gets the volume-weighted mean of the input voxels it overlaps. The total amount of each tissue
    and the bounds of the fractions (in [0, 1], sum at most 1) are preserved.

    Parameters
    ----------
    fractions
        Fractions with shape `(..., *spatial)`. The field of view is the same for input and output.
    shape
        Output spatial shape, with as many elements as there are spatial dimensions.

    Returns
    -------
        Resampled fractions with shape `(..., *shape)`. Integer input is converted to float32.
    """
    if not fractions.is_floating_point():
        fractions = fractions.float()
    for axis, n_out in enumerate(shape, start=fractions.ndim - len(shape)):
        n_in = fractions.shape[axis]
        if n_in == n_out:
            continue
        edges_in = torch.linspace(0, 1, n_in + 1, device=fractions.device, dtype=torch.float64)
        edges_out = torch.linspace(0, 1, n_out + 1, device=fractions.device, dtype=torch.float64)
        overlap = (
            torch.minimum(edges_out[1:, None], edges_in[None, 1:])
            - torch.maximum(edges_out[:-1, None], edges_in[None, :-1])
        ).clamp_min(0)
        weights = (overlap / overlap.sum(-1, keepdim=True)).to(fractions.dtype)  # (n_out, n_in)
        fractions = torch.tensordot(fractions.movedim(axis, -1), weights, dims=([-1], [1])).movedim(-1, axis)
    return fractions


class PhantomDraws(Dataclass, auto_reduce_repeats=False):
    """Random draws used to create a `TissuePhantom`, one entry per sample."""

    seed: torch.Tensor
    """Seed of each sample `(batch,)`. All other draws follow from it."""

    affine: torch.Tensor
    """Affine map `(batch, 3, 4)` from output to input positions (z, y, x) [m], relative to the centers of the grids.

    Includes flips and the shift that centers the tissue."""

    deformation_noise: torch.Tensor
    """Coarse noise `(batch, 3, nz, ny, nx)` of the smooth displacement field, before scaling."""

    deformation_scale: torch.Tensor
    """Displacement [m] per unit of noise `(batch,)`, after reduction to meet the Jacobian floor."""

    b0_coefficients: torch.Tensor
    """Spherical-harmonic coefficients of the B0 map `(batch, n)` [Hz].

    See `~mr2.phantoms.b0map_from_sh_coefficients`."""

    b1_noise: torch.Tensor
    """Coarse noise `(batch, 2, nz, ny, nx)` of the B1 magnitude and phase."""

    phase_noise: torch.Tensor
    """Coarse noise `(batch, 2, nz, ny, nx)` of the M0 magnitude and phase texture."""

    coil_radius: torch.Tensor
    """Relative radius of the birdcage coil `(batch,)`."""

    coil_phase: torch.Tensor
    """Global phase of the coils `(batch,)` [rad]."""

    lesions: torch.Tensor
    """Lesions `(batch, n_lesions, 15)`: center (z, y, x) [m], semi-axes [m], rotation (3 x 3, row-major).

    NaN rows were not placed."""

    @property
    def shape(self) -> torch.Size:
        """Batch shape."""
        return self.seed.shape


@dataclass
class TissueComponent:
    """One tissue class of a `TissuePhantom`, for simulators that sum the signal of the tissues in a voxel."""

    name: str
    """Class name."""

    m0: torch.Tensor
    """Complex M0 of this class (fraction times proton density times phase texture) `(batch, z, y, x)`."""

    r1: torch.Tensor
    """Longitudinal relaxation rate `(batch,)` [1/s]."""

    r2: torch.Tensor
    """Transverse relaxation rate `(batch,)` [1/s]."""

    r2prime: torch.Tensor
    """Reversible transverse relaxation rate `(batch,)` [1/s]."""

    adc: torch.Tensor
    """Apparent diffusion coefficient `(batch,)` [m^2/s]."""

    b0: torch.Tensor
    """Off-resonance including the chemical shift of this class `(batch, z, y, x)` [Hz]."""


class TissuePhantom(Dataclass, auto_reduce_repeats=False):
    """Batched phantom of tissue fractions with per-sample tissue properties and fields.

    The phantom stores the fraction of each tissue class per voxel, with the remainder being air, and one value per
    class and sample for each tissue property. Two views are available:

    - `maps` returns averaged parameter maps, a segmentation and a mask, for example as targets for neural networks.
    - `components` returns one component per class, for simulators that sum the signal of the tissues in a voxel.

    Use `~mr2.phantoms.TissuePhantomAugmentation` to create a phantom from BrainWeb fractions.
    Indexing selects samples along the batch dimension.
    """

    fractions: torch.Tensor
    """Tissue fractions `(batch, classes, z, y, x)`, in [0, 1] with sum at most 1. The remainder is air."""

    m0: torch.Tensor
    """Proton density relative to water `(batch, classes)`."""

    r1: torch.Tensor
    """Longitudinal relaxation rate `(batch, classes)` [1/s]."""

    r2: torch.Tensor
    """Transverse relaxation rate `(batch, classes)` [1/s]."""

    r2prime: torch.Tensor
    """Reversible transverse relaxation rate `(batch, classes)` [1/s]. T2* = 1 / (r2 + r2prime)."""

    adc: torch.Tensor
    """Apparent diffusion coefficient `(batch, classes)` [m^2/s]."""

    chemical_shift: torch.Tensor
    """Chemical shift `(batch, classes)` [Hz]."""

    b0: torch.Tensor
    """Off-resonance `(batch, z, y, x)` [Hz], without chemical shift."""

    b1: torch.Tensor
    """Relative complex transmit field `(batch, z, y, x)`."""

    phase: torch.Tensor
    """Complex texture of M0 `(batch, z, y, x)`, magnitude around 1."""

    csm: torch.Tensor | None
    """Coil sensitivities `(batch, coils, z, y, x)`, or `None`."""

    fov: SpatialDimension[float]
    """Field of view [m]."""

    classnames: tuple[str, ...] = field(default=())
    """Name of each class. If empty, the classes are named by their index."""

    draws: PhantomDraws | None = None
    """Random draws used to create the phantom."""

    def __post_init__(self) -> None:
        """Name the classes if no names are given."""
        n_classes = self.fractions.shape[1]
        if not self.classnames:
            self.classnames = tuple(str(i) for i in range(n_classes))
        elif len(self.classnames) != n_classes:
            raise ValueError(f'Got {len(self.classnames)} class names for {n_classes} classes.')

    @property
    def batch_size(self) -> int:
        """Number of samples."""
        return self.fractions.shape[0]

    @property
    def shape(self) -> torch.Size:
        """Batch shape."""
        return self.fractions.shape[:1]

    @property
    def voxel_size(self) -> SpatialDimension[float]:
        """Voxel size [m]."""
        nz, ny, nx = self.fractions.shape[-3:]
        return SpatialDimension(self.fov.z / nz, self.fov.y / ny, self.fov.x / nx)

    def __getitem__(self, index: int | slice | Sequence[int] | torch.Tensor) -> Self:  # type: ignore[override]
        """Select samples along the batch dimension."""
        if isinstance(index, torch.Tensor) and index.ndim == 0:
            index = int(index)
        if isinstance(index, int):
            index = slice(index, index + 1 if index != -1 else None)

        def select(data: object) -> object:
            if isinstance(data, torch.Tensor):
                return data[index]
            if isinstance(data, PhantomDraws):
                return data.apply(select, recurse=False)
            return data

        return self.apply(select, recurse=False)

    def maps(self) -> dict[str, torch.Tensor]:
        """Get averaged parameter maps.

        Relaxation rates and the diffusion coefficient are averaged over the classes in a voxel, weighted by the
        fraction times the proton density of each class. Times are the reciprocal of the averaged rates.
        Voxels without signal have rates, times and diffusion coefficient 0.

        Returns
        -------
            Dictionary with tensors of shape `(batch, z, y, x)`:

            - `m0`: complex M0, the sum of fraction times proton density, times the phase texture.
            - `r1`, `r2`, `r2star` [1/s] and `t1`, `t2`, `t2star` [s].
            - `adc` [m^2/s].
            - `fat_fraction`: signal fraction of classes with a chemical shift.
            - `b0` [Hz] and `b1`.
            - `tissueclass`: index of the largest class, -1 where the fractions sum to at most 0.5.
            - `mask`: voxels where the fractions sum to more than 0.5 in the voxel and all its neighbors.
              Neighbors outside the grid are ignored, so tissue at the border of the grid is not excluded.

            and `csm` `(batch, coils, z, y, x)` if the phantom has coil sensitivities.
        """
        weights = self.fractions * self.m0[..., None, None, None]  # (batch, classes, z, y, x)
        total = weights.sum(1)
        has_signal = total > 0
        safe_total = torch.where(has_signal, total, 1.0)

        def average(values: torch.Tensor) -> torch.Tensor:
            mean = torch.einsum('bc...,bc->b...', weights, values) / safe_total
            return torch.where(has_signal, mean, 0.0)

        def reciprocal(values: torch.Tensor) -> torch.Tensor:
            return torch.where(values > 0, values.reciprocal(), 0.0)

        r1 = average(self.r1)
        r2 = average(self.r2)
        r2star = average(self.r2 + self.r2prime)
        foreground = self.fractions.sum(1) > 0.5
        kernel = torch.ones(1, 1, 3, 3, 3, device=foreground.device)
        mask = torch.nn.functional.conv3d((~foreground)[:, None].float(), kernel, padding=1)[:, 0] < 1
        tissueclass = torch.where(foreground, self.fractions.argmax(1), -1)
        result = {
            'm0': total * self.phase,
            'r1': r1,
            'r2': r2,
            'r2star': r2star,
            't1': reciprocal(r1),
            't2': reciprocal(r2),
            't2star': reciprocal(r2star),
            'adc': average(self.adc),
            'fat_fraction': average((self.chemical_shift != 0).to(self.r1)),
            'b0': self.b0,
            'b1': self.b1,
            'tissueclass': tissueclass,
            'mask': mask,
        }
        if self.csm is not None:
            result['csm'] = self.csm
        return result

    def components(self) -> tuple[TissueComponent, ...]:
        """Get one component per tissue class.

        Returns
        -------
            One `TissueComponent` per class, in the order of `classnames`.
        """
        return tuple(
            TissueComponent(
                name=name,
                m0=self.fractions[:, i] * self.m0[:, i, None, None, None] * self.phase,
                r1=self.r1[:, i],
                r2=self.r2[:, i],
                r2prime=self.r2prime[:, i],
                adc=self.adc[:, i],
                b0=self.b0 + self.chemical_shift[:, i, None, None, None],
            )
            for i, name in enumerate(self.classnames)
        )

    def resample(self, shape: SpatialDimension[int]) -> Self:
        """Resample to another grid with the same field of view.

        The fractions are resampled conservatively (see `resample_fractions`), the smooth fields linearly.

        Parameters
        ----------
        shape
            New grid shape.

        Returns
        -------
            Resampled phantom.
        """
        size = shape.zyx

        def interpolate(data: torch.Tensor) -> torch.Tensor:
            batch_shape = data.shape[:-3]
            flat = data.reshape(-1, 1, *data.shape[-3:])
            if flat.is_complex():
                flat = torch.view_as_real(flat).moveaxis(-1, 1).flatten(1, 2)
                out = torch.nn.functional.interpolate(flat, size=size, mode='trilinear', align_corners=False)
                out = torch.view_as_complex(out.unflatten(1, (-1, 2)).moveaxis(2, -1).contiguous())
            else:
                out = torch.nn.functional.interpolate(flat, size=size, mode='trilinear', align_corners=False)
            return out.reshape(*batch_shape, *size)

        new = self.clone()
        new.fractions = resample_fractions(self.fractions, size)
        new.b0 = interpolate(self.b0)
        new.b1 = interpolate(self.b1)
        new.phase = interpolate(self.phase)
        new.csm = None if self.csm is None else interpolate(self.csm)
        return new
