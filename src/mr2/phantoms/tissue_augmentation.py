"""Batched augmentation of tissue fractions into a `TissuePhantom`."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import torch

from mr2.data.SpatialDimension import SpatialDimension
from mr2.phantoms.b0map import b0map_from_sh_coefficients, random_b0_sh_coefficients
from mr2.phantoms.brainweb import ALL_CLASSES
from mr2.phantoms.coils import birdcage_2d
from mr2.phantoms.tissue_phantom import PhantomDraws, TissuePhantom, resample_fractions
from mr2.phantoms.tissues import BRAINWEB_TISSUES, GAMMA_BAR, TissueProperties, sample_tissue_table

BRAINWEB_CLASSES = tuple(c for c in ALL_CLASSES if c != 'bck')  # typos: ignore
"""Class names of the BrainWeb fractions, in the order of the files written by `download_brainweb`."""

AIR_SUSCEPTIBILITY_PPM = 0.36
"""Volume susceptibility of air [ppm, SI] [Schenck1996]_."""

SUSCEPTIBILITY_PPM: Mapping[str, float] = MappingProxyType({'skl': -11.05})
"""Volume susceptibility [ppm, SI] of classes that differ from water (-9.05 ppm [Schenck1996]_).

Cortical bone is about 2 ppm more diamagnetic than water.

References
----------
.. [Schenck1996] Schenck JF (1996) The role of magnetic susceptibility in magnetic resonance imaging: MRI magnetic
   compatibility of the first and second kinds. Med Phys 23:815-850. https://doi.org/10.1118/1.597854
"""
WATER_SUSCEPTIBILITY_PPM = -9.05
"""Volume susceptibility of water [ppm, SI] [Schenck1996]_."""


@dataclass(frozen=True)
class AffineConfig:
    """Random affine transform."""

    max_rotation: tuple[float, float, float] = (10.0, 10.0, 10.0)
    """Maximum rotation [degree] about the z, y and x axes. Rotation about z is in the (y, x) plane."""

    max_shear: float = 0.05
    """Maximum shear (off-diagonal element of the shear matrix)."""

    max_scaling: float = 0.1
    """Maximum relative change of size, per axis."""

    max_translation: float = 0.02
    """Maximum translation [m] per axis."""

    p_flip: tuple[float, float, float] = (0.0, 0.0, 0.5)
    """Probability of a flip along z, y and x. x is left-right for BrainWeb."""


@dataclass(frozen=True)
class DeformationConfig:
    """Smooth random deformation."""

    amplitude: float = 0.002
    """Standard deviation of the displacement [m]."""

    correlation_length: float = 0.03
    """Spacing of the random control points [m]."""

    jacobian_floor: float = 0.5
    """Minimum Jacobian determinant of the deformation on the output grid, at most 1.

    The displacement is halved until it is met, and set to zero if it is still not met after ten halvings."""

    def __post_init__(self) -> None:
        """Check the configuration."""
        if not self.jacobian_floor <= 1:
            raise ValueError('The Jacobian floor must be at most 1, the determinant without deformation.')


@dataclass(frozen=True)
class B0Config:
    """Off-resonance field."""

    sigma_ppm: float = 0.1
    """Standard deviation of the degree-one spherical-harmonic coefficients [ppm]."""

    max_degree: int = 3
    """Maximum spherical-harmonic degree."""

    susceptibility: bool = False
    """Add the field of the air-tissue susceptibility differences. Needs a 3D volume, not a single slice."""

    shim_order: int | None = 2
    """Order of the polynomial removed from the susceptibility field inside the head (scanner shim), or `None`."""


@dataclass(frozen=True)
class B1Config:
    """Smooth complex transmit field."""

    center_brightening: float | None = None
    """Relative increase of the B1 magnitude in the center. `None` uses 0.05 at 1.5 T, 0.2 at 3 T and 0.6 at 7 T."""

    center_width: float = 0.08
    """Standard deviation [m] of the Gaussian center brightening."""

    magnitude: float = 0.05
    """Standard deviation of the smooth relative variation of the magnitude."""

    phase: float = 0.2
    """Standard deviation of the smooth phase [rad]."""

    correlation_length: float = 0.1
    """Spacing of the random control points [m]."""


@dataclass(frozen=True)
class PhaseConfig:
    """Smooth texture of M0."""

    magnitude: float = 0.05
    """Standard deviation of the relative variation of the magnitude."""

    phase: float = 0.5
    """Standard deviation of the phase [rad]."""

    correlation_length: float = 0.05
    """Spacing of the random control points [m]."""


@dataclass(frozen=True)
class CoilConfig:
    """Birdcage receive coils, see `~mr2.phantoms.coils.birdcage_2d`."""

    n_coils: int = 8
    """Number of coils."""

    radius: tuple[float, float] = (1.2, 1.8)
    """Range of the relative coil radius."""


@dataclass(frozen=True)
class LesionConfig:
    """White matter lesions as their own class `lesion`.

    Each lesion is an ellipsoid with a soft edge, centered in white matter. It replaces the white matter it covers,
    so the sum of the fractions in each voxel is unchanged.
    """

    count: tuple[int, int] = (0, 3)
    """Range (inclusive) of the number of lesions."""

    size: tuple[float, float] = (0.003, 0.012)
    """Range of the length of the major axis [m], drawn log-uniform. The other axes are 0.5 to 1 times as long."""

    edge: float = 0.0005
    """Width of the soft edge [m]."""


_STREAMS = ('affine', 'deformation', 'lesions', 'tissues', 'b0', 'b1', 'phase', 'coils')
_CENTER_BRIGHTENING = ((1.5, 3.0, 7.0), (0.05, 0.2, 0.6))


def _generator(seed: int, stream: str) -> torch.Generator:
    """Get an independent random number generator for one sample and stream."""
    return torch.Generator().manual_seed(hash((seed, _STREAMS.index(stream))) & (2**63 - 1))


def _positions(
    shape: Sequence[int], fov: Sequence[float], device: torch.device | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Positions (z, y, x) [m] of the voxel centers relative to the center of the grid, shape `(*shape, 3)`."""
    axes = [
        ((torch.arange(n, device=device, dtype=dtype) + 0.5) / n - 0.5) * f for n, f in zip(shape, fov, strict=True)
    ]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), -1)


def _coarse_shape(shape: Sequence[int], fov: Sequence[float], correlation_length: float) -> tuple[int, ...]:
    return tuple(1 if n == 1 else max(2, round(f / correlation_length) + 1) for n, f in zip(shape, fov, strict=True))


def _upsample(noise: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Interpolate coarse noise `(batch, channels, *coarse)` linearly to `(batch, channels, *shape)`."""
    return torch.nn.functional.interpolate(noise, size=tuple(shape), mode='trilinear', align_corners=True)


def _jacobian_determinant(displacement: torch.Tensor, spacing: Sequence[float]) -> torch.Tensor:
    """Jacobian determinant of p -> p + displacement(p), displacement `(batch, 3, z, y, x)`."""
    jac = [[torch.zeros_like(displacement[:, 0]) + float(i == j) for j in range(3)] for i in range(3)]
    for j in range(3):
        if displacement.shape[2 + j] < 2:
            continue
        gradient = torch.gradient(displacement, spacing=spacing[j], dim=2 + j)[0]
        for i in range(3):
            jac[i][j] = jac[i][j] + gradient[:, i]
    return (
        jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0])
    )


def _rotation(angles: torch.Tensor) -> torch.Tensor:
    """Rotation matrix in (z, y, x) coordinates from angles [rad] about the z, y and x axes."""
    a, b, c = angles.tolist()
    rz = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = torch.tensor([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rx = torch.tensor([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def susceptibility_b0(
    chi: torch.Tensor,
    fov: SpatialDimension[float],
    field_strength: float,
    padding: float = 2.0,
) -> torch.Tensor:
    """Calculate the off-resonance caused by a susceptibility distribution.

    Uses the Fourier dipole kernel with the Lorentz sphere correction, 1/3 - kz^2/k^2, with B0 along z.
    The k = 0 term is set to zero, so only field differences are defined.

    Parameters
    ----------
    chi
        Susceptibility relative to the surrounding medium (SI, dimensionless) `(..., z, y, x)`.
    fov
        Field of view [m].
    field_strength
        Field strength [T].
    padding
        Factor of zero padding per axis against wrap-around.

    Returns
    -------
        Off-resonance [Hz] `(..., z, y, x)`.
    """
    shape = chi.shape[-3:]
    padded = [max(n, math.ceil(n * padding)) if n > 1 else 1 for n in shape]
    voxel = [f / n for f, n in zip(fov.zyx, shape, strict=True)]
    k = torch.meshgrid(
        *[torch.fft.fftfreq(n, d, device=chi.device, dtype=torch.float64) for n, d in zip(padded, voxel, strict=True)],
        indexing='ij',
    )
    k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    kernel = torch.where(k2 > 0, 1 / 3 - k[0] ** 2 / torch.where(k2 > 0, k2, 1), 0.0)
    spectrum = torch.fft.fftn(chi.to(torch.float64), s=padded, dim=(-3, -2, -1))
    field = torch.fft.ifftn(spectrum * kernel, dim=(-3, -2, -1)).real[..., : shape[0], : shape[1], : shape[2]]
    return (field * GAMMA_BAR * field_strength).to(chi.dtype)


def shim(field: torch.Tensor, mask: torch.Tensor, order: int = 2, stride: int = 2) -> torch.Tensor:
    """Remove the least-squares polynomial fit inside a mask from a field.

    Parameters
    ----------
    field
        Field `(batch, z, y, x)`.
    mask
        Voxels used for the fit `(batch, z, y, x)`.
    order
        Maximum total order of the polynomial in z, y and x.
    stride
        Use every `stride`-th voxel along each axis for the fit.

    Returns
    -------
        Field minus the fitted polynomial. Terms with a power along an axis that is not smaller than the number of
        sampled planes inside the mask along this axis are left out of the fit, for example the z terms in a volume
        with one sampled slice.
    """
    shape = field.shape[-3:]
    coords = _positions(shape, [1.0, 1.0, 1.0], field.device, torch.float64).unbind(-1)
    powers = [(a, b, c) for a in range(order + 1) for b in range(order + 1 - a) for c in range(order + 1 - a - b)]
    basis = torch.stack([coords[0] ** a * coords[1] ** b * coords[2] ** c for a, b, c in powers])  # (n, z, y, x)
    sub = (slice(None), slice(None, None, stride), slice(None, None, stride), slice(None, None, stride))
    a = basis[sub].flatten(1).double()  # (n, voxels)
    result = field.clone()
    for i in range(field.shape[0]):
        masked = mask[i][sub[1:]]
        # a power along an axis needs more sampled planes than the power, otherwise the term is left out
        planes = [int(masked.any(dim=[d for d in range(3) if d != axis]).sum()) for axis in range(3)]
        keep = torch.tensor(
            [all(p < n for p, n in zip(power, planes, strict=True)) for power in powers], device=field.device
        )
        weights = masked.flatten().double()
        if weights.sum() < keep.sum() or not keep.any():
            continue
        b = field[i][sub[1:]].flatten().double()
        gram = (a[keep] * weights) @ a[keep].T
        # the pseudo-inverse also works on CUDA if the basis is still rank-deficient inside the mask
        coefficients = torch.linalg.pinv(gram, hermitian=True) @ ((a[keep] * weights) @ b)
        fit = torch.einsum('n,n...->...', coefficients.to(field.dtype), basis[keep].to(field.dtype))
        result[i] = field[i] - fit
    return result


@dataclass
class TissuePhantomAugmentation:
    """Batched random augmentation of tissue fractions into a `TissuePhantom`.

    The fractions are resampled to the output grid with a random affine transform and a smooth random deformation,
    and optionally get white matter lesions. Then tissue properties are drawn per sample, and B0, B1, an M0 texture
    and coil sensitivities are generated. All steps after reading the fractions run batched on their device.

    Each sample has a seed. The draws of each step (affine, deformation, lesions, tissues, B0, B1, texture, coils)
    use their own generator derived from this seed, so changing one step does not change the others, and the result of
    a sample does not depend on the other samples in the batch. All draws are recorded in `TissuePhantom.draws`.

    Example
    -------
    ::

        dataset = BrainwebFractions(downsample=2)
        loader = torch.utils.data.DataLoader(dataset, batch_size=2)
        augment = TissuePhantomAugmentation(
            SpatialDimension(96, 128, 128), SpatialDimension(0.192, 0.256, 0.256), input_voxel_size=0.001
        )
        for fractions in loader:
            phantom = augment(fractions.cuda())
            targets = phantom.maps()
            components = phantom.components()
    """

    shape: SpatialDimension[int]
    """Output grid shape (z, y, x). Use z = 1 with an input slab for 2D."""

    fov: SpatialDimension[float]
    """Output field of view [m]."""

    input_voxel_size: float | SpatialDimension[float] = 0.0005
    """Voxel size of the input fractions [m]. BrainWeb is 0.5 mm isotropic."""

    classnames: Sequence[str] = BRAINWEB_CLASSES
    """Name of each input class."""

    field_strength: float = 3.0
    """Field strength [T], used for the tissue table, the chemical shift, the B0 scale and the B1 default."""

    tissues: Mapping[str, TissueProperties] | None = None
    """Tissue properties. `None` uses `BRAINWEB_TISSUES` at `field_strength`."""

    tissue_spread: float = 1.0
    """Factor applied to the standard deviations of the tissue properties."""

    affine: AffineConfig | None = field(default_factory=AffineConfig)
    """Random affine transform, or `None` for none.

    In both cases, the center of mass of the tissue is moved to the center of the output field of view."""

    deformation: DeformationConfig | None = field(default_factory=DeformationConfig)
    """Smooth random deformation, or `None` for none."""

    lesions: LesionConfig | None = None
    """White matter lesions, or `None` for none."""

    b0: B0Config | None = field(default_factory=B0Config)
    """Off-resonance, or `None` for zero."""

    b1: B1Config | None = field(default_factory=B1Config)
    """Transmit field, or `None` for one."""

    phase: PhaseConfig | None = field(default_factory=PhaseConfig)
    """M0 texture, or `None` for one."""

    coils: CoilConfig | None = field(default_factory=CoilConfig)
    """Coil sensitivities, or `None` for none."""

    def __post_init__(self) -> None:
        """Check the configuration."""
        if self.tissues is None and self.field_strength not in BRAINWEB_TISSUES:
            raise ValueError(f'No tissue table for {self.field_strength} T, choose from {list(BRAINWEB_TISSUES)}.')
        if self.b0 is not None and self.b0.susceptibility and self.shape.z == 1:
            raise ValueError('The susceptibility field needs a 3D output, not a single slice.')
        if self.lesions is not None and 'wht' not in self.classnames:  # typos: ignore
            raise ValueError('Lesions need a white matter class "wht".')  # typos: ignore

    @property
    def output_classnames(self) -> tuple[str, ...]:
        """Class names of the phantom."""
        return (*self.classnames, 'lesion') if self.lesions is not None else tuple(self.classnames)

    def _seeds(self, batch_size: int, seed: int | Sequence[int] | torch.Tensor | None) -> list[int]:
        if seed is None:
            return torch.randint(0, 2**62, (batch_size,)).tolist()
        if isinstance(seed, int):
            return torch.randint(0, 2**62, (batch_size,), generator=torch.Generator().manual_seed(seed)).tolist()
        seeds = [int(s) for s in seed]
        if len(seeds) != batch_size:
            raise ValueError(f'Got {len(seeds)} seeds for {batch_size} samples.')
        return seeds

    def __call__(
        self, fractions: torch.Tensor, seed: int | Sequence[int] | torch.Tensor | None = None
    ) -> TissuePhantom:
        """Create a phantom.

        Parameters
        ----------
        fractions
            Tissue fractions `(batch, classes, z, y, x)`, uint8 (0 to 255) or float (0 to 1).
            A single slice (z = 1) needs an output with z = 1 and only rotates, shears and deforms in-plane.
        seed
            An int for the whole batch, one seed per sample, or `None` for random seeds.

        Returns
        -------
            Phantom on the device of `fractions`.
        """
        if fractions.ndim != 5 or fractions.shape[1] != len(self.classnames):
            raise ValueError(f'Expected fractions of shape (batch, {len(self.classnames)}, z, y, x).')
        planar = fractions.shape[2] == 1
        if planar and self.shape.z != 1:
            raise ValueError('A single input slice needs an output with z = 1.')
        device = fractions.device
        batch_size = fractions.shape[0]
        seeds = self._seeds(batch_size, seed)
        shape, fov = self.shape.zyx, self.fov.zyx
        input_voxel = (
            self.input_voxel_size.zyx
            if isinstance(self.input_voxel_size, SpatialDimension)
            else (self.input_voxel_size,) * 3
        )
        input_fov = [n * v for n, v in zip(fractions.shape[2:], input_voxel, strict=True)]
        output_voxel = [f / n for f, n in zip(fov, shape, strict=True)]

        # conservative downsampling to about the output resolution avoids aliasing in the interpolation
        target = [
            max(1, round(f / v)) if v > iv else n
            for f, v, iv, n in zip(input_fov, output_voxel, input_voxel, fractions.shape[2:], strict=True)
        ]
        if planar:
            target[0] = 1
        scale = 1 / 255 if fractions.dtype == torch.uint8 else 1.0
        source = torch.stack(
            [resample_fractions(fractions[:, c].float() * scale, target) for c in range(fractions.shape[1])], 1
        )

        affine = self._affine(source, seeds, input_fov, planar)
        positions = _positions(shape, fov, device)  # (z, y, x, 3)
        sample_positions = (
            torch.einsum('bij,zyxj->bzyxi', affine[:, :, :3], positions) + affine[:, None, None, None, :, 3]
        )
        deformation_noise, deformation_scale, displacement = self._deformation(seeds, shape, fov, planar, device)
        if displacement is not None:
            sample_positions = sample_positions + affine[:, None, None, None, :, :3].matmul(
                displacement.moveaxis(1, -1)[..., None]
            ).squeeze(-1)
        grid = (sample_positions / (torch.tensor(input_fov, device=device) / 2)).flip(-1)
        if planar:
            grid[..., 2] = 0
        warped = torch.nn.functional.grid_sample(
            source, grid, mode='bilinear', padding_mode='zeros', align_corners=False
        )
        warped = warped.clamp(0, 1)
        warped = warped / warped.sum(1, keepdim=True).clamp_min(1)

        warped, lesions = self._lesions(warped, seeds, positions)

        table = sample_tissue_table(
            BRAINWEB_TISSUES[self.field_strength] if self.tissues is None else self.tissues,
            self.output_classnames,
            [_generator(s, 'tissues') for s in seeds],
            self.field_strength,
            spread=self.tissue_spread,
        )
        b0, b0_coefficients = self._b0(warped, seeds)
        b1, b1_noise = self._b1(seeds, positions)
        texture, phase_noise = self._phase(seeds, positions)
        csm, coil_radius, coil_phase = self._coils(seeds)

        draws = PhantomDraws(
            seed=torch.tensor(seeds),
            affine=affine.cpu(),
            deformation_noise=deformation_noise,
            deformation_scale=deformation_scale,
            b0_coefficients=b0_coefficients,
            b1_noise=b1_noise,
            phase_noise=phase_noise,
            coil_radius=coil_radius,
            coil_phase=coil_phase,
            lesions=lesions,
        ).to(device)
        return TissuePhantom(
            fractions=warped,
            **{k: v.to(device) for k, v in table.items()},
            b0=b0,
            b1=b1,
            phase=texture,
            csm=None if csm is None else csm.to(device),
            fov=SpatialDimension(*fov),
            classnames=self.output_classnames,
            draws=draws,
        )

    def _affine(self, source: torch.Tensor, seeds: list[int], input_fov: Sequence[float], planar: bool) -> torch.Tensor:
        """Affine maps (batch, 3, 4) from output to input positions, including the shift to the tissue center."""
        positions = _positions(source.shape[2:], input_fov, source.device)
        weights = source.sum(1)  # (batch, z, y, x)
        center = torch.einsum('bzyx,zyxi->bi', weights, positions) / weights.flatten(1).sum(1).clamp_min(1e-6)[:, None]
        affines = []
        for s in seeds:
            matrix = torch.eye(3)
            translation = torch.zeros(3)
            if self.affine is not None:
                g = _generator(s, 'affine')
                config = self.affine
                angles = (torch.rand(3, generator=g) * 2 - 1) * torch.deg2rad(torch.tensor(config.max_rotation))
                shear = (torch.rand(3, generator=g) * 2 - 1) * config.max_shear
                scaling = 1 + (torch.rand(3, generator=g) * 2 - 1) * config.max_scaling
                translation = (torch.rand(3, generator=g) * 2 - 1) * config.max_translation
                flip = torch.where(torch.rand(3, generator=g) < torch.tensor(config.p_flip), -1.0, 1.0)
                if planar:
                    angles[1:] = 0
                    shear[1:] = 0
                    translation[0] = 0
                    flip[0] = 1
                shear_matrix = torch.tensor(
                    [[1.0, shear[1].item(), shear[2].item()], [0.0, 1.0, shear[0].item()], [0.0, 0.0, 1.0]]
                )
                if planar:
                    shear_matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, shear[0].item()], [0.0, 0.0, 1.0]])
                matrix = _rotation(angles) @ shear_matrix @ torch.diag(1 / scaling) @ torch.diag(flip)
            affines.append(torch.cat([matrix, translation[:, None]], 1))
        affine = torch.stack(affines).to(source.device)
        affine[:, :, 3] += center
        if planar:
            affine[:, 0, 3] = 0
        return affine

    def _deformation(
        self, seeds: list[int], shape: Sequence[int], fov: Sequence[float], planar: bool, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Smooth displacement (batch, 3, z, y, x) [m] that meets the Jacobian floor."""
        if self.deformation is None:
            return torch.zeros(len(seeds), 3, 1, 1, 1), torch.zeros(len(seeds)), None
        config = self.deformation
        coarse = _coarse_shape(shape, fov, config.correlation_length)
        noise = torch.stack([torch.randn(3, *coarse, generator=_generator(s, 'deformation')) for s in seeds])
        if planar:
            noise[:, 0] = 0
        scale = torch.full((len(seeds),), config.amplitude, device=device)
        # the Jacobian is checked on the output grid, where the displacement is used
        spacing = [f / n for f, n in zip(fov, shape, strict=True)]
        unit = _upsample(noise.to(device), shape)

        def too_small(scale: torch.Tensor) -> torch.Tensor:
            determinant = _jacobian_determinant(unit * scale[:, None, None, None, None], spacing)
            return determinant.flatten(1).amin(1) < config.jacobian_floor

        for _ in range(10):
            failed = too_small(scale)
            if not failed.any():
                break
            scale = torch.where(failed, scale / 2, scale)
        else:
            scale = torch.where(too_small(scale), 0.0, scale)
        return noise, scale.cpu(), unit * scale[:, None, None, None, None]

    def _lesions(
        self, fractions: torch.Tensor, seeds: list[int], positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add the lesion class, replacing white matter."""
        if self.lesions is None:
            return fractions, torch.zeros(len(seeds), 0, 15)
        config = self.lesions
        wm_index = list(self.classnames).index('wht')  # typos: ignore
        records = torch.full((len(seeds), config.count[1], 15), torch.nan)
        lesion = torch.zeros_like(fractions[:, 0])
        flat_positions = positions.reshape(-1, 3)
        for i, s in enumerate(seeds):
            g = _generator(s, 'lesions')
            count = int(torch.randint(config.count[0], config.count[1] + 1, (1,), generator=g))
            candidates = (fractions[i, wm_index] > 0.9).flatten().float()
            cumulative = candidates.cumsum(0)
            total = cumulative[-1]
            cover = torch.zeros_like(lesion[i])
            for j in range(config.count[1]):
                u, log_size, ratio_1, ratio_2 = torch.rand(4, generator=g, dtype=torch.float64).tolist()
                rotation = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))[0]
                if j >= count or total == 0:
                    continue  # draws are still made, so the number of lesions does not change the others
                index = torch.searchsorted(cumulative, torch.tensor(u, device=cumulative.device) * total).clamp_max(
                    len(cumulative) - 1
                )
                center = flat_positions[index]
                low, high = math.log(config.size[0] / 2), math.log(config.size[1] / 2)
                major = math.exp(low + (high - low) * log_size)
                axes = torch.tensor([major, major * (0.5 + 0.5 * ratio_1), major * (0.5 + 0.5 * ratio_2)])
                local = (positions - center) @ rotation.to(positions)
                radius = (local / axes.to(positions)).norm(dim=-1)
                cover = torch.maximum(cover, torch.sigmoid((1 - radius) * axes.mean().item() / config.edge))
                records[i, j] = torch.cat([center.cpu().double(), axes.double(), rotation.flatten()]).float()
            lesion[i] = fractions[i, wm_index] * cover
        fractions = fractions.clone()
        fractions[:, wm_index] -= lesion
        return torch.cat([fractions, lesion[:, None]], 1), records

    def _b0(self, fractions: torch.Tensor, seeds: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Off-resonance (batch, z, y, x) [Hz] and the spherical-harmonic coefficients."""
        shape, fov = self.shape.zyx, self.fov.zyx
        device = fractions.device
        if self.b0 is None:
            return torch.zeros(len(seeds), *shape, device=device), torch.zeros(len(seeds), 0)
        config = self.b0
        hz_per_ppm = 1e-6 * GAMMA_BAR * self.field_strength
        coefficients = torch.stack(
            [
                random_b0_sh_coefficients(
                    config.max_degree,
                    config.sigma_ppm * hz_per_ppm,
                    seed=int(torch.randint(0, 2**31, (1,), generator=_generator(s, 'b0'))),
                )
                for s in seeds
            ]
        )
        # the field is smooth: evaluate on a coarse grid that spans the voxel centers, then interpolate
        coarse = tuple(min(n, 32) for n in shape)
        span = [f * (1 - 1 / n) for f, n in zip(fov, shape, strict=True)]
        maps = torch.stack(
            [b0map_from_sh_coefficients(SpatialDimension(*coarse), SpatialDimension(*span), c) for c in coefficients]
        )
        b0 = _upsample(maps[:, None].float().to(device), shape)[:, 0]
        if config.susceptibility:
            chi_ppm = torch.tensor(
                [SUSCEPTIBILITY_PPM.get(name, WATER_SUSCEPTIBILITY_PPM) for name in self.output_classnames],
                device=device,
            )
            chi = torch.einsum('bc...,c->b...', fractions, (chi_ppm - AIR_SUSCEPTIBILITY_PPM) * 1e-6)
            field = susceptibility_b0(chi, self.fov, self.field_strength)
            if config.shim_order is not None:
                field = shim(field, fractions.sum(1) > 0.5, config.shim_order)
            b0 = b0 + field
        return b0, coefficients.float()

    def _b1(self, seeds: list[int], positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Relative complex transmit field (batch, z, y, x)."""
        shape, fov = self.shape.zyx, self.fov.zyx
        device = positions.device
        if self.b1 is None:
            return torch.ones(len(seeds), *shape, dtype=torch.complex64, device=device), torch.zeros(
                len(seeds), 2, 1, 1, 1
            )
        config = self.b1
        coarse = _coarse_shape(shape, fov, config.correlation_length)
        noise = torch.stack([torch.randn(2, *coarse, generator=_generator(s, 'b1')) for s in seeds])
        smooth = _upsample(noise.to(device), shape)
        center = config.center_brightening
        if center is None:
            center = float(np.interp(self.field_strength, *_CENTER_BRIGHTENING))
        brightening = 1 + center * torch.exp(-positions.square().sum(-1) / (2 * config.center_width**2))
        magnitude = brightening * torch.exp(config.magnitude * smooth[:, 0])
        return torch.polar(magnitude, config.phase * smooth[:, 1]), noise

    def _phase(self, seeds: list[int], positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Complex M0 texture (batch, z, y, x)."""
        shape, fov = self.shape.zyx, self.fov.zyx
        device = positions.device
        if self.phase is None:
            return torch.ones(len(seeds), *shape, dtype=torch.complex64, device=device), torch.zeros(
                len(seeds), 2, 1, 1, 1
            )
        config = self.phase
        coarse = _coarse_shape(shape, fov, config.correlation_length)
        noise = torch.stack([torch.randn(2, *coarse, generator=_generator(s, 'phase')) for s in seeds])
        smooth = _upsample(noise.to(device), shape)
        return torch.polar(torch.exp(config.magnitude * smooth[:, 0]), config.phase * smooth[:, 1]), noise

    def _coils(self, seeds: list[int]) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Coil sensitivities (batch, coils, z, y, x), constant along z."""
        if self.coils is None:
            return None, torch.zeros(len(seeds)), torch.zeros(len(seeds))
        config = self.coils
        radius, phase, maps = [], [], []
        for s in seeds:
            g = _generator(s, 'coils')
            r = config.radius[0] + (config.radius[1] - config.radius[0]) * torch.rand(1, generator=g).item()
            p = 2 * math.pi * torch.rand(1, generator=g).item()
            csm = birdcage_2d(config.n_coils, SpatialDimension(1, self.shape.y, self.shape.x), r)[0]
            maps.append(csm.expand(-1, self.shape.z, -1, -1) * complex(math.cos(p), math.sin(p)))
            radius.append(r)
            phase.append(p)
        return torch.stack(maps).to(torch.complex64), torch.tensor(radius), torch.tensor(phase)
