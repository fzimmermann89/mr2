# %% [markdown]
# # Gaussian splat reconstruction
#
# **Gaussian splatting** represents an image as a sum of overlapping Gaussians.
# To reconstruct an MR image, we fit their complex coefficients $a_j$, centers
# $\mu_j$ and widths $\sigma_j$ to the measured k-space data.
#
# $$x(r) = \sum_{j=1}^N a_j \, G(r-\mu_j;\sigma_j).$$
#
# Each Gaussian $G$ has unit integral, so $a_j$ gives its total complex signal.
# Its center can lie between pixels and its width can differ along each axis.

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

# Avoid slow CPU arithmetic in the far tails of the Gaussians.
torch.set_flush_denormal(True)
torch.set_num_threads(min(4, torch.get_num_threads()))

grid = SpatialDimension(z=1, y=64, x=64)
coefficients = torch.tensor([[[1.0, 1.0j, -1.0]]])
centers = torch.tensor([[[-14.0, 2.0, 14.0], [-9.5, 15.0, -10.0]]])
widths = torch.tensor([[[3.0, 8.0, 5.0], [8.0, 3.0, 5.0]]])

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
# to sample accurately on the image grid. For the three broad Gaussians
# above, the two spectra agree closely.

# %%
trajectory = KTrajectoryCartesian.fullysampled(grid)
sampled_model = FourierOp(grid, grid, trajectory) @ splat
analytic_model = GaussianSplatKSpaceOp(grid, trajectory)

(k_sampled,) = sampled_model(coefficients, centers, widths)
(k_analytic,) = analytic_model(coefficients, centers, widths)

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
# For the 14 coils in the [A4IM IBT 0.6 T brain data](https://doi.org/10.5281/zenodo.18847561)
# (Malich and Kozerke, CC BY 4.0), each Gaussian has one complex coefficient per
# coil. All coils share its center and widths. The reconstruction combines the
# fitted coil images using Walsh sensitivity maps.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show data preparation"}
from mr2.data import KData
from mr2.phantoms import a4im_lowfield

path = a4im_lowfield.download_ibt()
dataset = a4im_lowfield.IBTDataset(path, acquisition='t1w', individual_averages=True)
repeats = dataset[0][:, 1:2].remove_readout_os()
scan = repeats[:1]

# %% [markdown]
# We fit the first repetition. For a lower-noise reference, we align the
# global phase of the other 13 repetitions and average their complex k-space
# data before direct reconstruction.

# %%
from mr2.algorithms.reconstruction import DirectReconstruction, GaussianSplatReconstruction

others = repeats.data[1:]
phase = (others * others[:1].conj()).sum(dim=(-5, -4, -3, -2, -1), keepdim=True).angle()
average = (others * torch.exp(-1j * phase)).mean(dim=0, keepdim=True)
ref_scan = KData(header=scan.header, traj=scan.traj, data=average)
reference = DirectReconstruction(ref_scan)(ref_scan).rss().squeeze()

# %% [markdown]
# How much of the head can a few Gaussians describe? We vary `n_gaussians`
# and give each fit the same number of Adam steps (`max_iterations`).

# %%
fits: dict[int, torch.Tensor] = {}
for n in (1, 8, 64):
    reconstruction = GaussianSplatReconstruction(scan, n_gaussians=n, max_iterations=60, learning_rate=0.1, seed=42)
    fits[n] = reconstruction(scan).rss().squeeze()

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show plotting code"}
vmax = reference.quantile(0.999).item()
fig, axes = plt.subplots(1, 4, figsize=(10, 3.5), layout='constrained')
for ax, image, title in zip(
    axes,
    (fits[1], fits[8], fits[64], reference),
    ('1 Gaussian', '8 Gaussians', '64 Gaussians', 'Reference'),
    strict=True,
):
    ax.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis('off')
plt.show()

# %% [markdown]
# We compare all fits after 60 Adam steps so each has the same optimization
# budget. With 4,096 Gaussians we continue to step 200 to see how the image
# changes as the model fits the finer details and noise in a single repetition.

# %%
from mr2.algorithms.csm import walsh
from mr2.algorithms.optimizers import OptimizerStatus

steps = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, *range(20, 200, 5)]
history: dict[int, torch.Tensor] = {}


def record_fit(status: OptimizerStatus) -> None:
    """Save coil images at the selected Adam steps."""
    step = status['iteration_number'] + 1
    if step in steps:
        history[step] = status['solution'][0]


sampled = GaussianSplatReconstruction(
    scan, n_gaussians=4096, max_iterations=200, learning_rate=0.1, seed=42, callback=record_fit
)
sampled_image = sampled(scan)


def combine(coils: torch.Tensor) -> torch.Tensor:
    """Combine the intermediate coil images as in the final reconstruction."""
    return (walsh(coils, smoothing_width=5).conj() * coils).sum(dim=-4).abs().squeeze()


fits[4096] = combine(history[60])

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show additional fits and animation code"}
from matplotlib.animation import ArtistAnimation

counts = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
for n in counts:
    if n not in fits:
        reconstruction = GaussianSplatReconstruction(scan, n_gaussians=n, max_iterations=60, learning_rate=0.1, seed=42)
        fits[n] = reconstruction(scan).rss().squeeze()


def animate(images: list[tuple[str, torch.Tensor]], interval: int) -> ArtistAnimation:
    """Display labeled reconstructions on the same intensity scale."""
    fig, ax = plt.subplots(figsize=(4, 5.6), facecolor='black')
    fig.subplots_adjust(0, 0, 1, 0.93)
    ax.axis('off')
    frames = []
    for label, image in images:
        frame = ax.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
        title = ax.text(0.5, 1.02, label, transform=ax.transAxes, ha='center', color='white')
        frames.append([frame, title])
    plt.close(fig)
    return ArtistAnimation(fig, frames, interval=interval)


plt.rcParams['animation.html'] = 'jshtml'
animate([('1 Gaussian' if n == 1 else f'{n:,} Gaussians', fits[n]) for n in counts], interval=450)

# %% [markdown]
# ## Fitting 4,096 Gaussians
#
# Adam updates the centers, widths and complex coefficients together.
# The animation shows the first few steps in detail, then every fifth step
# through step 200.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show fitting animation code"}
progress = [(f'Adam step {step}', combine(coils)) for step, coils in history.items()]
progress.append(('Adam step 200', sampled_image.rss().squeeze()))
animate(progress, interval=200)

# %% [markdown]
# ## Single-repetition reconstruction
#
# For separable trajectories, `analytic=True` selects the analytic model.
# We compare both models after 60 steps from the same initial centers.

# %%
analytic = GaussianSplatReconstruction(
    scan, n_gaussians=4096, max_iterations=60, learning_rate=0.1, seed=42, analytic=True
)
images = {
    'Direct': DirectReconstruction(scan)(scan).rss().squeeze(),
    'Sampled': fits[4096],
    'Analytic': analytic(scan).rss().squeeze(),
}

# %% [markdown]
# We compute the root-mean-square error (RMSE) over the entire magnitude image.
# Smoothing the noisy background lowers this error, so compare the cortical
# detail with the reference as well.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show comparison code"}
fig, axes = plt.subplots(1, 4, figsize=(11, 4), layout='constrained')
for axis, (name, image) in zip(axes, {**images, 'Reference': reference}.items(), strict=True):
    axis.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
    rmse = (image - reference).square().mean().sqrt()
    axis.set_title(f'{name}\nRMSE {rmse:.2f}' if name in images else 'Reference\n13 repetitions')
    axis.axis('off')
plt.show()
