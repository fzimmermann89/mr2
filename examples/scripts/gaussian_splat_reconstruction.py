# %% [markdown]
# # Gaussian splat reconstruction of low-field brain MRI
#
# We reconstruct one four-coil T1-weighted slice from [M4Raw](https://doi.org/10.1038/s41597-023-02181-4)
# at 0.3 T. We fit the first acquisition and keep two repeats for comparison.
#
# Set `data_dir` to the parent of `multicoil_val`. If the files are missing,
# the [Zenodo archive](https://doi.org/10.5281/zenodo.8056074) requires a 3 GB
# download and about 6 GB of disk space during extraction.
#
# Together, the two fits took about 1 s on an RTX 4080 and 2 min 50 s on a
# Xeon E5-2687W v3 (four threads). PyTorch allocated up to 1.05 GiB of
# GPU memory and reserved up to 2.09 GiB. Timings exclude data loading.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download details"}
from pathlib import Path

from mr2.phantoms.a4im_lowfield import download_zenodo_files

data_dir = Path.home() / 'data' / 'm4raw'
files = [data_dir / 'multicoil_val' / f'2022061204_T1{repeat:02d}.h5' for repeat in (1, 2, 3)]
if not all(path.exists() for path in files):
    download_zenodo_files(8056074, 'M4RawV1.5_multicoil_val.zip', data_dir, progress=True)

# %%
import matplotlib.pyplot as plt
import torch
from mr2.algorithms.reconstruction import DirectReconstruction, GaussianSplatReconstruction
from mr2.phantoms import M4RawDataset

repeats = M4RawDataset(files, single_slice=True)[9]
scan = repeats[:1].to('cuda' if torch.cuda.is_available() else 'cpu')

# %% [markdown]
# ## Fit the first acquisition
#
# Adam fits the centers and widths shared by the coils, plus a complex coefficient
# per coil and Gaussian. [Walsh adaptive coil combination](https://pubmed.ncbi.nlm.nih.gov/10800033/)
# then produces a single image.
#
# - **Sampled** evaluates the Gaussians on a pixel grid before applying the FFT.
# - **Analytic** follows [MR-blob](https://archive.ismrm.org/2024/1911_Bqs6msPdq.html)
#   and evaluates each Gaussian's Fourier transform at the measured frequencies.
#   This avoids aliasing from sampling narrow Gaussians on a pixel grid.
#
# We chose the blob count and stopping point on participant 2022061203.
# The same seed gives both fits the same starting centers.

# %%
images = {'Direct': DirectReconstruction(scan)(scan).data.abs().squeeze().cpu()}
for name, analytic in [('Sampled', False), ('Analytic', True)]:
    recon = GaussianSplatReconstruction(scan, analytic=analytic, n_gaussians=16_384, max_iterations=50, seed=42)
    images[name] = recon(scan).data.abs().squeeze().cpu()

# %% [markdown]
# ## Compare with the other repeats
#
# We average the magnitudes of repeats two and three to avoid phase cancellation.
# All images use the same intensity scale. Lower normalized root-mean-square
# error (NRMSE) means closer agreement with the repeat average.

# %%
held_out = repeats[1:]
reference = DirectReconstruction(held_out)(held_out).data.abs().mean(0).squeeze()
vmax = reference.quantile(0.999).item()

fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), layout='constrained')
for axis, (name, image) in zip(axes, {**images, 'Reference': reference}.items(), strict=True):
    axis.imshow(image.rot90(-1).numpy(), cmap='gray', vmin=0, vmax=vmax)
    error = (image - reference).norm() / reference.norm()
    axis.set_title(f'{name}\nNRMSE {error:.1%}' if name in images else 'Reference\nRepeats 2 and 3')
    axis.axis('off')
plt.show()

# %% [markdown]
# On this slice, both Gaussian fits agree slightly better with the repeat
# average than the direct reconstruction does. Noise and motion between
# repeats limit what we can conclude from such small differences.

# %% [markdown]
# ## Watch the fit and build up the image
#
# On the left we repeat the sampled fit and show every second Adam step.
# On the right we add the **final** Gaussians in order of decreasing integrated
# signal (the norm of each Gaussian's complex coefficients across coils).
# Both panels use the final Walsh maps and the same brightness scale.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show animation code"}
from matplotlib.animation import ArtistAnimation
from mr2.data import CsmData, IData
from mr2.operators import GaussianSplatOp

history: list[torch.Tensor] = []
fit = GaussianSplatReconstruction(
    scan, n_gaussians=16_384, max_iterations=50, seed=42, callback=lambda step: history.append(step['solution'][0])
)
weights, centers, widths = fit.fit(scan)
combine = CsmData.from_idata_walsh(IData.from_tensor_and_kheader(history[-1], scan.header)).as_operator().H
render = combine @ GaussianSplatOp(scan.header.recon_matrix).to(scan.data.device)
order = weights.norm(dim=-2).flatten().argsort(descending=True)

fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), facecolor='black')
fig.subplots_adjust(0, 0, 1, 0.9, wspace=0.02)
frames = []
for step in range(2, len(history) + 1, 2):
    count = round(len(order) * (step / len(history)) ** 2)
    idx = order[:count]
    (current,) = combine(history[step - 1])
    (partial,) = render(weights[..., idx], centers[..., idx], widths[..., idx])
    frame = []
    for ax, image, label in zip(axes, (current, partial), (f'Adam step {step}', f'{count:,} Gaussians'), strict=True):
        ax.axis('off')
        frame.append(ax.imshow(image.abs().squeeze().rot90(-1).cpu().numpy(), cmap='gray', vmin=0, vmax=vmax))
        frame.append(ax.text(0.5, 1.03, label, transform=ax.transAxes, ha='center', color='white'))
    frames.append(frame)
plt.close(fig)
plt.rcParams['animation.html'] = 'jshtml'
ArtistAnimation(fig, frames, interval=180)
