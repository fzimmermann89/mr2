"""Global and locally low-rank reconstruction using PDHG."""

import math
from collections.abc import Callable, Sequence

import torch

from mr2.algorithms.optimizers.pdhg import PDHGStatus, pdhg
from mr2.algorithms.prewhiten_kspace import _prewhiten_tensor, prewhiten_kspace
from mr2.algorithms.reconstruction.DirectReconstruction import DirectReconstruction
from mr2.data.CsmData import CsmData
from mr2.data.DcfData import DcfData
from mr2.data.IData import IData
from mr2.data.KData import KData
from mr2.data.KNoise import KNoise
from mr2.operators import DensityCompensationOp, LinearOperator, PatchOp, SensitivityOp, ZeroPadOp
from mr2.operators.functionals import L2NormSquared, NuclearNorm
from mr2.utils import normalize_index


class _CasoratiOp(LinearOperator):
    """Arrange a volume or patch as a matrix with one column per series entry."""

    def __init__(self, series_dim: int, spatial_shape: Sequence[int]) -> None:
        super().__init__()
        self.series_dim = series_dim
        self.spatial_shape = tuple(spatial_shape)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x.flatten(-len(self.spatial_shape)).movedim(self.series_dim, -1),)

    def adjoint(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x.movedim(-1, self.series_dim).unflatten(-1, self.spatial_shape),)


class _SumNuclearNorm(NuclearNorm):
    """Sum matrix penalties before PDHG adds the scalar data fidelity to avoid broadcasting."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (super().forward(x)[0].sum(),)


class LowRankReconstruction(DirectReconstruction):
    r"""Reconstruct an image series with global or locally low-rank regularization.

    PDHG minimizes :math:`\frac12\|Ax-y\|_2^2 + \lambda\sum_p\|M_p x\|_*`.
    Each matrix has one row per spatial voxel and one column per series entry.
    For images shaped ``(*other, coils, z, y, x)``, select one of the leading
    ``other`` axes as the series. All remaining leading axes (including slices)
    and uncombined coils are independent. Global matrices span the full volume.

    Examples
    --------
    For ``(time, slice, coils, 1, y, x)``, reconstruct each slice independently::

        from mr2.algorithms.reconstruction import LowRankReconstruction

        global_recon = LowRankReconstruction(kdata, series_dim=0, regularization_weight=0.1)
        global_image = global_recon(kdata)

        local_recon = LowRankReconstruction(
            kdata, series_dim=0, patch_size=(8, 8), stride=(4, 4), regularization_weight=0.02
        )
        local_image = local_recon(kdata)

    The weights are illustrative. With 8 by 8 patches and stride 4, each interior
    voxel participates in four matrices. Omit ``stride`` for disjoint patches.
    """

    def __init__(
        self,
        kdata: KData | None = None,
        fourier_op: LinearOperator | None = None,
        csm: Callable | CsmData | SensitivityOp | None = CsmData.from_idata_walsh,
        noise: KNoise | None = None,
        dcf: DcfData | DensityCompensationOp | None = None,
        *,
        series_dim: int,
        regularization_weight: float,
        patch_size: Sequence[int] | None = None,
        stride: Sequence[int] | None = None,
        max_iterations: int = 100,
        tolerance: float = 0,
        callback: Callable[[PDHGStatus], bool | None] | None = None,
    ) -> None:
        """Initialize low-rank reconstruction.

        Parameters
        ----------
        kdata
            Reference data for estimating the Fourier operator, sensitivities and density compensation.
        fourier_op
            Acquisition operator excluding coil sensitivities. Inferred from `kdata` if omitted.
        csm
            Sensitivities, estimator, or `None` to reconstruct individual coils.
        noise
            Noise for prewhitening data and coil sensitivities. Supply explicit maps in the original coil basis.
        dcf
            Density compensation for the initial adjoint reconstruction and sensitivity estimation only.
        series_dim
            Positive or negative image axis indexing frames, contrasts or echoes.
        regularization_weight
            Nonnegative multiplier of the sum of nuclear norms. Each patch counts once, without
            normalization by matrix size or overlap. Smaller strides can require smaller weights.
        patch_size
            `None` for global reconstruction, (y, x) for independent planes or (z, y, x) for volumes.
            Centered zero-padding extends the image just enough to cover every voxel.
        stride
            Spatial steps between patches, at most the patch size. Defaults to disjoint patches.
        max_iterations
            Maximum number of PDHG iterations.
        tolerance
            Relative change in the image for early stopping. Zero disables this check.
        callback
            Receives PDHG status after each iteration. Return `False` to stop.
        """
        super().__init__(kdata, fourier_op, csm, noise, dcf)
        if noise is not None and isinstance(csm, CsmData | SensitivityOp):
            assert self.csm_op is not None
            self.csm_op = SensitivityOp(_prewhiten_tensor(self.csm_op.csm_tensor, noise))
        if not math.isfinite(regularization_weight) or regularization_weight < 0:
            raise ValueError('regularization_weight must be finite and nonnegative')
        if patch_size is None and stride is not None:
            raise ValueError('stride requires patch_size')
        if patch_size is not None:
            if len(patch_size) not in (2, 3) or any(p <= 0 for p in patch_size):
                raise ValueError('patch_size must contain two or three positive sizes')
            if stride is None:
                stride = patch_size
            if len(stride) != len(patch_size) or any(s <= 0 or s > p for s, p in zip(stride, patch_size, strict=True)):
                raise ValueError('stride must have one positive step per patch dimension, at most the patch size')
        self.series_dim = series_dim
        self.regularization_weight = regularization_weight
        self.patch_size = patch_size
        self.stride = stride
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.callback = callback

    def _regularization_operator(self, shape: torch.Size) -> LinearOperator:
        """Form one Casorati matrix per volume or spatial patch."""
        series_dim = normalize_index(len(shape), self.series_dim)
        if series_dim >= len(shape) - 4:
            raise ValueError('series_dim must precede the coil and spatial dimensions')

        if self.patch_size is None:
            return _CasoratiOp(series_dim, shape[-3:])

        size = self.patch_size
        assert self.stride is not None
        dim = tuple(range(-len(size), 0))
        original = shape[-len(size) :]
        padded = tuple(
            p + max(0, math.ceil((n - p) / s)) * s for n, p, s in zip(original, size, self.stride, strict=True)
        )
        patches = PatchOp(dim, size, self.stride, domain_size=padded)
        # PatchOp prepends a patch index to the image dimensions.
        return _CasoratiOp(series_dim + 1, size) @ patches @ ZeroPadOp(dim, original, padded)

    def forward(self, kdata: KData) -> IData:
        """Reconstruct the series and retain its original axis order."""
        if self.noise is not None:
            kdata = prewhiten_kspace(kdata, self.noise)
        acquisition = self.fourier_op @ self.csm_op if self.csm_op is not None else self.fourier_op
        initial_data = self.dcf_op(kdata.data)[0] if self.dcf_op is not None else kdata.data
        (initial,) = acquisition.H(initial_data)
        fidelity = 0.5 * L2NormSquared(target=kdata.data)
        penalty = _SumNuclearNorm(weight=self.regularization_weight)
        (image,) = pdhg(
            f=fidelity | penalty,
            g=None,
            operator=acquisition % self._regularization_operator(initial.shape),
            initial_values=(initial,),
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            callback=self.callback,
        )
        return IData.from_tensor_and_kheader(image, kdata.header)
