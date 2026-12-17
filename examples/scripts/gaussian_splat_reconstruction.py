# %% [markdown]
# # Gaussian splat reconstruction of low-field brain MRI
#
# Can we recover a brain image from half the phase-encoding lines? We use a
# single-coil T2-weighted scan from the [A4IM OSI² ONE dataset](https://doi.org/10.5281/zenodo.19661402)
# acquired at 47 mT at Leiden University Medical Center (van den Broek et al.,
# CC BY 4.0). The first run downloads the 288 MB LLR archive.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download details"}
from mr2.phantoms import a4im_lowfield

path = a4im_lowfield.download_osi2(subsets='llr')

# %% [markdown]
# ## Keep half the lines
#
# We transform the fully sampled volume along the slice direction and take
# slice 31, as in the LLR example. We keep 24 central lines and randomly select 44 others.
# The complete slice serves as our reference.

# %%
import matplotlib.pyplot as plt
import torch
from mr2.data import KData, KHeader, SpatialDimension
from mr2.data.traj_calculators import KTrajectoryCartesian
from mr2.operators import FastFourierOp, GaussianSplatOp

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
scan = scan.to('cuda' if torch.cuda.is_available() else 'cpu')

# %% [markdown]
# ## Fit Gaussians to the measured lines
#
# Adam optimizes each Gaussian's complex intensity, center and widths.
# Both fits start from the same centers and minimize the squared k-space error.
#
# - **Sampled** draws the Gaussians on a pixel grid before applying the FFT.
# - **Analytic** evaluates their Fourier transforms directly at the measured
#   frequencies, following [MR-blob](https://archive.ismrm.org/2024/1911_Bqs6msPdq.html).
#   This avoids aliasing from sampling narrow Gaussians on a pixel grid.

# %%
from mr2.algorithms.reconstruction import DirectReconstruction, GaussianSplatReconstruction

history: list[torch.Tensor] = []
sampled = GaussianSplatReconstruction(
    scan, n_gaussians=2048, max_iterations=100, seed=42, callback=lambda step: history.append(step['solution'][0])
)
weights, centers, widths = sampled.fit(scan)
analytic = GaussianSplatReconstruction(scan, analytic=True, n_gaussians=2048, max_iterations=100, seed=42)
images = {
    'Direct': DirectReconstruction(scan, csm=None)(scan).data,
    'Sampled': history[-1],
    'Analytic': analytic(scan).data,
}

# %% [markdown]
# ## Compare with the fully sampled slice
#
# All panels use the same brightness scale. Lower normalized root-mean-square
# error (NRMSE) means closer agreement with the fully sampled magnitude image.

# %%
vmax = reference.quantile(0.999).item()
fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), layout='constrained')
for axis, (name, result) in zip(axes, {**images, 'Reference': reference}.items(), strict=True):
    image = result.abs().squeeze().cpu()
    axis.imshow(image.rot90().numpy(), cmap='gray', vmin=0, vmax=vmax)
    error = (image - reference).norm() / reference.norm()
    axis.set_title(f'{name}\nNRMSE {error:.1%}' if name in images else 'Reference\nFully sampled')
    axis.axis('off')
plt.show()

# %% [markdown]
# ## Watch the fit and build up the image
#
# On the left, Adam updates all 2,048 Gaussians together. On the right, we
# add the final Gaussians in order of decreasing absolute integrated intensity.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show animation code"}
from matplotlib.animation import ArtistAnimation

render = GaussianSplatOp(matrix).to(scan.data.device)
order = weights.abs().flatten().argsort(descending=True)
fig, axes = plt.subplots(1, 2, figsize=(7, 4.3), facecolor='black')
fig.subplots_adjust(0, 0, 1, 0.9, wspace=0.02)
frames = []
for step in range(4, len(history) + 1, 4):
    count = round(len(order) * (step / len(history)) ** 2)
    idx = order[:count]
    (partial,) = render(weights[..., idx], centers[..., idx], widths[..., idx])
    frame = []
    for ax, image, label in zip(
        axes, (history[step - 1], partial), (f'Adam step {step}', f'{count:,} Gaussians'), strict=True
    ):
        ax.axis('off')
        frame.append(ax.imshow(image.abs().squeeze().rot90().cpu().numpy(), cmap='gray', vmin=0, vmax=vmax))
        frame.append(ax.text(0.5, 1.03, label, transform=ax.transAxes, ha='center', color='white'))
    frames.append(frame)
plt.close(fig)
plt.rcParams['animation.html'] = 'jshtml'
ArtistAnimation(fig, frames, interval=180)
