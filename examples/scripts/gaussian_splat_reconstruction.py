# %% [markdown]
# # Gaussian splat reconstruction
#
# In **Gaussian splatting**, we represent the MR image as a sum of overlapping
# Gaussians. Each Gaussian contributes signal to several pixels. Its center can
# lie between pixels, and its width can differ along each image axis.
# Reconstructing the image means fitting the positions, widths and complex
# intensities of these Gaussians to the measured k-space data.
#
# For a single coil, the image at position $r$ is
#
# $$x(r) = \sum_{j=1}^N a_j \, G(r-\mu_j;\sigma_j).$$
#
# Here $G$ is a Gaussian with unit integral, so $a_j$ is the integrated complex
# signal of the $j$-th Gaussian. The center $\mu_j$ determines where it contributes
# and the standard deviations $\sigma_j$ determine how far it spreads.

# %% [markdown]
# ## From Gaussian parameters to an image and k-space
#
# We first use `~mr2.operators.GaussianSplatOp` to draw three Gaussians.
# Each column describes one Gaussian. The coefficients have one row per coil.
# Centers and widths are given in pixels in $(y,x)$ order, with the origin
# at the center of the image.

# %%
import matplotlib.pyplot as plt
import torch
from mr2.data import SpatialDimension
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.operators import FourierOp, GaussianSplatKSpaceOp, GaussianSplatOp

grid = SpatialDimension(z=1, y=64, x=64)
coefficients = torch.tensor([[1.0, 1.0j, -1.0]])
centers = torch.tensor([[-14.0, 2.0, 14.0], [-9.5, 15.0, -10.0]])
widths = torch.tensor([[3.0, 8.0, 5.0], [8.0, 3.0, 5.0]])

splat = GaussianSplatOp(grid)
(image,) = splat(coefficients, centers, widths)

# %% [markdown]
# We can predict the measured signal in two ways. The **sampled** model
# applies `~mr2.operators.FourierOp` to the image on the pixel grid.
# The **analytic** model uses the fact that the Fourier transform of a
# Gaussian is another Gaussian. A wider Gaussian in the image gives a narrower
# Gaussian in k-space, and moving its center introduces a phase ramp.
#
# Following [MR-blob](https://archive.ismrm.org/2024/1911_Bqs6msPdq.html),
# `~mr2.operators.GaussianSplatKSpaceOp` evaluates this transform directly at the
# sampling locations. This avoids aliasing when a Gaussian is too narrow
# to sample accurately on the image grid.

# %%
trajectory = KTrajectoryCartesian.fullysampled(grid)
sampled_model = FourierOp(grid, grid, trajectory) @ splat
analytic_model = GaussianSplatKSpaceOp(grid, trajectory)

(k_sampled,) = sampled_model(coefficients, centers, widths)
(k_analytic,) = analytic_model(coefficients, centers, widths)

# %% [markdown]
# The first Gaussian is wide along $x$, the second along $y$, and the third
# is circular. For these widths, the two models agree closely. We show the
# magnitude and phase near the center of k-space. Try moving one Gaussian
# by changing its center and observe how the phase pattern changes.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show plotting code"}
from matplotlib.colors import PowerNorm

magnitude = k_sampled.squeeze()[24:41, 24:41].abs()
phase = k_analytic.squeeze()[24:41, 24:41].angle()
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout='constrained')
axes[0].imshow(image.squeeze().abs().numpy(), cmap='gray')
axes[1].imshow(magnitude.numpy(), cmap='gray', norm=PowerNorm(0.35))
phase_plot = axes[2].imshow(phase.numpy(), cmap='twilight', vmin=-torch.pi, vmax=torch.pi, interpolation='nearest')
fig.colorbar(phase_plot, ax=axes[2], shrink=0.8, ticks=[-torch.pi, 0, torch.pi]).set_ticklabels(['-π', '0', 'π'])
for ax, title in zip(axes, ('Image magnitude', 'Sampled k-space magnitude', 'Analytic k-space phase'), strict=True):
    ax.set_title(title)
    ax.axis('off')
plt.show()

# %% [markdown]
# ## Using `~mr2.algorithms.reconstruction.GaussianSplatReconstruction`
#
# Let $y$ denote the acquired k-space data and $A$ either of the two models above.
# We jointly optimize all Gaussian parameters using Adam to solve
#
# $$\min_{a,\mu,\sigma} \frac{1}{2}\|A(a,\mu,\sigma)-y\|_2^2.$$
#
# We use a retrospectively undersampled 47 mT brain scan from the
# [A4IM OSI² ONE dataset](https://doi.org/10.5281/zenodo.19661402)
# (van den Broek et al., CC BY 4.0). The example runs on CPU and downloads 288 MB on the first run.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show data preparation"}
from mr2.data import KData, KHeader
from mr2.operators import FastFourierOp
from mr2.phantoms import a4im_lowfield

path = a4im_lowfield.download_osi2(subsets='llr')
dataset = a4im_lowfield.OSI2Dataset(path, subsets='llr', subjects=9147, acquisition='t2w', noise_correction=True)
volume = dataset.load(next(file for file in dataset.files if file.stem.endswith('_R1')))
(kspace,) = FastFourierOp(dim=(-3,)).H(volume.data)
slice_kspace = kspace[:, :, 31:32]
reference = FastFourierOp().H(slice_kspace)[0].abs().squeeze()

matrix = SpatialDimension(1, 136, 150)
fov = SpatialDimension(0.005, 0.205, 0.225)
traj = KTrajectoryCartesian.gaussian_variable_density(matrix, acceleration=2, n_center=24, seed=42)
lines = traj.ky.flatten().long() + matrix.y // 2
scan = KData(header=KHeader(matrix, matrix, fov, fov), traj=traj, data=slice_kspace[..., lines, :])
if torch.cuda.is_available():
    scan = scan.cuda()
else:
    torch.set_num_threads(min(2, torch.get_num_threads()))

# %% [markdown]
# How much of the head can we describe with just a few Gaussians?
# We fit each model independently to the same `~mr2.data.KData`.
# `n_gaussians` fixes the number of Gaussians and `max_iterations` sets
# the number of Adam steps. Unit density weights let us initialize from the
# zero-filled image. Calling the reconstruction returns an `~mr2.data.IData` object.

# %%
from mr2.algorithms.reconstruction import DirectReconstruction, GaussianSplatReconstruction
from mr2.data import DcfData

dcf = DcfData(torch.ones_like(scan.traj.ky))
fits: dict[int, torch.Tensor] = {}
for n in (1, 3, 16):
    reconstruction = GaussianSplatReconstruction(
        scan, n_gaussians=n, max_iterations=60, learning_rate=0.1, dcf=dcf, seed=42
    )
    fits[n] = reconstruction(scan).data.abs().squeeze().cpu()

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show small fits"}
vmax = reference.quantile(0.999).item()
fig, axes = plt.subplots(1, 4, figsize=(10, 3), layout='constrained')
for ax, image, title in zip(
    axes,
    (fits[1], fits[3], fits[16], reference),
    ('1 Gaussian', '3 Gaussians', '16 Gaussians', 'Reference'),
    strict=True,
):
    ax.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')
plt.show()

# %% [markdown]
# One Gaussian gives a broad oval. With more Gaussians, the fit can capture
# variations within the head. We now use 2,048 Gaussians and compare the two
# forward models. On a separable trajectory, `analytic=True` switches from
# the default sampled model to the analytic Fourier transform.

# %%
reconstruction = GaussianSplatReconstruction(
    scan, n_gaussians=2048, max_iterations=60, learning_rate=0.1, dcf=dcf, analytic=True, seed=42
)
result = reconstruction(scan)

# %% [markdown]
# To inspect the Gaussians themselves, use `fit`. It returns the three arguments
# of `GaussianSplatOp` in the same order as above. We use this interface for
# the sampled model and record the intermediate images for the animation.
# The same seed gives both fits the same initial centers.

# %%
history: list[torch.Tensor] = []
sampled = GaussianSplatReconstruction(
    scan,
    n_gaussians=2048,
    max_iterations=60,
    learning_rate=0.1,
    dcf=dcf,
    seed=42,
    callback=lambda step: history.append(step['solution'][0]),
)
coefficients, centers, widths = sampled.fit(scan)
render = GaussianSplatOp(scan.header.recon_matrix).to(scan.data.device)
(sampled_image,) = render(coefficients, centers, widths)

# %% [markdown]
# ## Keep the measured lines
#
# The fitted image need not reproduce the measured samples exactly. For this
# single-coil Cartesian scan, we can replace the predicted values on the
# acquired lines by adding the adjoint of the residual to the image.
# This leaves the Gaussian prediction on the missing lines unchanged.

# %%
fourier = sampled.fourier_op
(prediction,) = fourier(sampled_image)
(correction,) = fourier.H(scan.data - prediction)
corrected = sampled_image + correction

# %% [markdown]
# We compare both fits and the corrected sampled image with a zero-filled
# direct reconstruction. Lower normalized root-mean-square error (NRMSE)
# means closer agreement with the fully sampled magnitude image.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show comparison code"}
images = {
    'Zero-filled': DirectReconstruction(scan, csm=None, dcf=dcf)(scan).data,
    'Sampled': sampled_image,
    'Analytic': result.data,
    'Corrected': corrected,
}
fig, axes = plt.subplots(1, 5, figsize=(12, 3.2), layout='constrained')
for axis, (name, data) in zip(axes, {**images, 'Reference': reference}.items(), strict=True):
    image = data.abs().squeeze().cpu()
    axis.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
    error = (image - reference).norm() / reference.norm()
    axis.set_title(f'{name}\nNRMSE {error:.1%}' if name in images else 'Reference\nFully sampled')
    axis.axis('off')
plt.show()

# %% [markdown]
# ## More iterations or more Gaussians?
#
# On the left we follow one fit with 2,048 Gaussians. On the right each
# image comes from a separate fit with 60 Adam steps. Even with one Gaussian,
# the optimizer can move and resize it to match the measured signal.
# We reuse the fits above and run the sampled reconstruction for the remaining counts.

# %%
counts = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
fits[2048] = sampled_image.abs().squeeze().cpu()
for n in counts:
    if n not in fits:
        reconstruction = GaussianSplatReconstruction(
            scan, n_gaussians=n, max_iterations=60, learning_rate=0.1, dcf=dcf, seed=42
        )
        fits[n] = reconstruction(scan).data.abs().squeeze().cpu()

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show animation code"}
from matplotlib.animation import ArtistAnimation

fig, axes = plt.subplots(1, 2, figsize=(7, 4.6), facecolor='black')
fig.subplots_adjust(0, 0, 1, 0.84, wspace=0.02)
frames = []
for i, n in enumerate(counts, start=1):
    step = 1 + round((len(history) - 1) * (i / len(counts)) ** 2)
    current = history[step - 1].abs().squeeze().cpu()
    labels = (f'2,048 Gaussians\nAdam step {step}', f'60 Adam steps\n{n:,} Gaussian' + ('s' if n > 1 else ''))
    frame = []
    for ax, image, label in zip(axes, (current, fits[n]), labels, strict=True):
        ax.axis('off')
        frame.append(ax.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax))
        frame.append(ax.text(0.5, 1.03, label, transform=ax.transAxes, ha='center', color='white'))
    frames.append(frame)
plt.close(fig)
plt.rcParams['animation.html'] = 'jshtml'
ArtistAnimation(fig, frames, interval=300)
