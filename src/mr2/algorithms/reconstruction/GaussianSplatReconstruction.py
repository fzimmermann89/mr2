"""Scan-specific reconstruction with Gaussian blobs."""

from collections.abc import Callable
from math import prod
from typing import Literal

import torch
from torch.nn.functional import normalize

from mr2.algorithms.optimizers.OptimizerStatus import OptimizerStatus
from mr2.algorithms.prewhiten_kspace import prewhiten_kspace
from mr2.algorithms.reconstruction.DirectReconstruction import DirectReconstruction
from mr2.algorithms.reconstruction.Reconstruction import ReconstructionProgress
from mr2.data import CsmData, DcfData, IData, KData, KNoise
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.operators import (
    DensityCompensationOp,
    FastFourierOp,
    GaussianSplatKSpaceOp,
    GaussianSplatOp,
    IdentityOp,
    LinearOperator,
    Operator,
    SensitivityOp,
)
from mr2.utils import RandomGenerator
from mr2.utils.filters import gaussian_filter

_GaussianOp = Operator[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor]]


class GaussianSplatReconstruction(DirectReconstruction):
    """Fit 2D or 3D Gaussian blobs to measured complex k-space with Adam.

    Each image or volume has a fixed number of axis-aligned blobs initialized from the
    density-compensated adjoint. By default, coils share centers and widths
    but have independent complex coefficients. Walsh maps estimated from the
    fitted coil images combine them into one complex image.
    """

    def __init__(
        self,
        kdata: KData | None = None,
        fourier_op: LinearOperator | None = None,
        csm: Callable[[IData], CsmData] | CsmData | SensitivityOp | None = CsmData.from_idata_walsh,
        noise: KNoise | None = None,
        dcf: DcfData | DensityCompensationOp | Literal['voronoi', 'pipe'] | None = 'pipe',
        *,
        analytic: bool = False,
        n_gaussians: int = 512,
        seed: int | None = None,
        max_iterations: int = 500,
        learning_rate: float = 0.03,
        callback: Callable[[OptimizerStatus], bool | None] | None = None,
        progress: Callable[[ReconstructionProgress], object] | None = print,
    ) -> None:
        """Configure the acquisition and Gaussian fit.

        Parameters
        ----------
        kdata
            Data for setting up the acquisition as in `DirectReconstruction`.
        fourier_op
            Optional custom image encoding operator for the sampled model.
        csm
            A callable estimates sensitivities from the fitted multicoil images
            for final combination. Defaults to `~mr2.data.CsmData.from_idata_walsh`.
            Pass `None` to return coil images. Explicit maps or a `SensitivityOp`
            enter the sampled forward model to fit a single object image.
        noise
            Noise data for prewhitening.
        dcf
            Density compensation used only for initialization. If ``'voronoi'`` or ``'pipe'``, calculated from `kdata`.
            If `None`, no compensation is performed.
        analytic
            Evaluate `~mr2.operators.GaussianSplatKSpaceOp` on a separable trajectory.
            Render the fitted spectrum on the full encoding grid with an inverse FFT.
            Otherwise render with `~mr2.operators.GaussianSplatOp` before encoding.
        n_gaussians
            Number of blobs per image or volume. Centers are sampled without replacement
            from the smoothed adjoint magnitude and its gradient.
        seed
            Optional seed for reproducible center sampling on the data device.
        max_iterations
            Number of Adam steps per reconstruction.
        learning_rate
            Adam step size for normalized intensities, centers in units of mean spacing and log widths.
        callback
            Receives the current image before coil combination and the iteration number. Return False to stop.
        progress
            Callback receiving `ReconstructionProgress` events during setup, recalculation and execution.
            Defaults to `print`. Pass `None` to disable progress output.
            Unlike `callback`, progress-only reporting does not render intermediate images per iteration.
        """
        if isinstance(csm, CsmData | SensitivityOp):
            maps, estimator = csm, None
        else:
            maps, estimator = None, csm
        if analytic and (fourier_op is not None or maps is not None):
            raise ValueError(
                'Analytic Gaussian encoding cannot use a custom Fourier operator or fixed sensitivity maps.'
            )
        if n_gaussians < 1:
            raise ValueError('n_gaussians must be positive.')
        super().__init__(kdata, fourier_op, maps, noise, dcf, progress=progress)
        self.csm_estimator = estimator
        self.analytic = analytic
        self.n_gaussians = n_gaussians
        self.seed = seed
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.callback = callback

    def _image_op(self, kdata: KData) -> _GaussianOp:
        """Render with the same boundary conditions as the fitted model."""
        recon = kdata.header.recon_matrix
        if not self.analytic:
            return GaussianSplatOp(recon).to(kdata.data.device)
        encoding = kdata.header.encoding_matrix
        spectrum = GaussianSplatKSpaceOp(encoding, KTrajectoryCartesian.fullysampled(encoding)).to(kdata.data.device)
        return FastFourierOp(recon_matrix=recon, encoding_matrix=encoding).H @ spectrum

    def _initial_geometry(self, magnitude: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample centers from the adjoint image and estimate local widths in pixels."""
        ndim = 2 if magnitude.shape[-3] == 1 else 3
        shape = magnitude.shape[-ndim:]
        if self.n_gaussians > prod(shape):
            raise ValueError('n_gaussians cannot exceed the number of voxels.')

        # Favor edges while keeping coverage of homogeneous tissue.
        dims = tuple(range(-ndim, 0))
        smooth = gaussian_filter(magnitude, 1.0, dim=dims, pad_mode='replicate')
        gradient = torch.linalg.vector_norm(torch.stack(torch.gradient(smooth, dim=dims)), dim=0)
        edges = normalize(gradient.flatten(-3), p=1, dim=-1)
        tissue = normalize(smooth.flatten(-3), p=1, dim=-1)
        density = (0.7 * edges + 0.3 * tissue).reshape(-1, prod(shape))
        generator = RandomGenerator(self.seed, device=density.device).generator if self.seed is not None else None
        indices = torch.multinomial(density + 1e-12, self.n_gaussians, generator=generator)
        indices = indices.reshape(*magnitude.shape[:-3], self.n_gaussians)
        centers = torch.stack(torch.unravel_index(indices, shape), dim=-2).to(magnitude)
        centers -= centers.new_tensor(shape)[:, None] // 2

        if self.n_gaussians == 1:
            # Span the field of view with four standard deviations so non-DC frequencies still carry signal.
            widths = (centers.new_tensor(shape) / 4).clamp_min(1)
            return centers, widths[:, None].expand_as(centers)

        # Exclude the center itself from its three nearest neighbors.
        distances = torch.cdist(centers.mT, centers.mT)
        nearest = distances.topk(min(4, self.n_gaussians), largest=False).values[..., 1:]
        return centers, nearest.mean(-1).unsqueeze(-2).expand_as(centers)

    def fit(self, kdata: KData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit a Gaussian mixture to a scan.

        Parameters
        ----------
        kdata
            Acquired complex k-space.

        Returns
        -------
            Integrated coefficients in input units, centers and standard deviations in pixels,
            ready for `~mr2.operators.GaussianSplatOp` or `~mr2.operators.GaussianSplatKSpaceOp`.
        """
        return self._fit(kdata, self._image_op(kdata))

    @torch.enable_grad()
    def _fit(self, kdata: KData, render: _GaussianOp) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit the parameters using the same renderer for callbacks and final output."""
        with self._progress_stage('initialization'):
            if self.noise is not None:
                kdata = prewhiten_kspace(kdata, self.noise)
            acquisition = self.fourier_op if self.csm_op is None else self.fourier_op @ self.csm_op
            model = render
            if self.analytic:  # the model predicts k-space, not an image
                model = GaussianSplatKSpaceOp(kdata.header.encoding_matrix, kdata.traj)
                acquisition = IdentityOp()

            with torch.no_grad():
                initial = self.direct_reconstruction(kdata, noise=False).data
                rss = torch.linalg.vector_norm(initial, dim=-4)
                scale = rss.square().mean((-3, -2, -1), keepdim=True).sqrt().clamp_min(torch.finfo(rss.dtype).eps)
                centers, widths = self._initial_geometry(rss / scale)
                gram, (target,) = acquisition.gram, acquisition.H(kdata.data / scale.unsqueeze(-4))

            # Optimize in mean blob spacings and mean voxel counts per blob.
            volume = prod(initial.shape[-3:]) / self.n_gaussians
            spacing = volume ** (1 / centers.shape[-2])
            weights = initial.new_zeros(*initial.shape[:-3], self.n_gaussians, requires_grad=True)
            positions = (centers / spacing).requires_grad_()
            log_widths = (widths - 0.5).log().requires_grad_()

            def parameters() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return weights * volume, positions * spacing, 0.5 + log_widths.exp()

            variables = (weights, positions, log_widths)
            optimizer = torch.optim.Adam(variables, lr=self.learning_rate)

        with self._iterative_progress('adam', self.max_iterations) as on_iteration:
            for iteration in range(self.max_iterations):
                optimizer.zero_grad()
                (prediction,) = model(*parameters())
                with torch.no_grad():  # gradient of the squared error in k-space with respect to the prediction
                    gradient = 2 * (gram(prediction)[0] - target)
                prediction.backward(gradient, inputs=variables)
                optimizer.step()
                if on_iteration is not None:
                    on_iteration(iteration + 1)
                if self.callback is not None:
                    with torch.no_grad():
                        (image,) = render(*parameters())
                        solution = image * scale.unsqueeze(-4)
                    if self.callback(OptimizerStatus(solution=(solution,), iteration_number=iteration)) is False:
                        break

        with torch.no_grad():
            coefficients, centers, widths = parameters()
            return coefficients * scale[..., 0], centers, widths

    def forward(self, kdata: KData) -> IData:
        """Fit fresh Gaussian parameters and return the image in the input units."""
        render = self._image_op(kdata)
        (result,) = render(*self._fit(kdata, render))
        image = IData.from_tensor_and_kheader(result, kdata.header)
        if self.csm_estimator is None or result.shape[-4] == 1:
            return image
        with self._progress_stage('csm'):
            (combined,) = self.csm_estimator(image).as_operator().H(result)
        return IData(data=combined, header=image.header)
