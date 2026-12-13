# %% [markdown]
# # Locally low-rank reconstruction of low-field brain MRI
#
# Here we use `~mr2.algorithms.reconstruction.LowRankReconstruction` to
# reconstruct four contrasts acquired at 47 mT. Each scan samples a different
# set of phase-encoding lines. The contrast changes, but many tissue boundaries
# remain in the same place. Locally low-rank (LLR) regularization exploits this
# shared structure [[Trzasko and Manduca 2011](https://archive.ismrm.org/2011/4371.html)].
#
# We use the [OSI² ONE dataset](https://doi.org/10.5281/zenodo.19661402)
# by van den Broek et al. (CC BY 4.0). The example runs on CPU and downloads
# the 288 MB LLR archive on the first run.

# %% [markdown]
# ## Load the accelerated scans
#
# We select the noise-corrected 3D turbo spin-echo scans of participant 9147.
# The scanner acquired the $R=2$ series with variable-density Poisson-disk
# sampling. We keep the separately acquired $R=1$ scans for comparison.

# %%
import mr2
import torch
from mr2.phantoms import a4im_lowfield

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download details"}
path = a4im_lowfield.download_osi2(subsets='llr')

# %%
dataset = a4im_lowfield.OSI2Dataset(path, subsets='llr', subjects=9147, noise_correction=True)

# %% [markdown]
# Each file contains one contrast. We join the four `~mr2.data.KData`
# objects along their first axis. The resulting shape is
# ``(contrast, coil, z, y, x) = (4, 1, 38, 136, 150)``.
# The filename prefix ``3T_T1w`` denotes a 3 T-like contrast acquired at
# 47 mT. The dataset labels the proton-density-weighted scan ``T1w``.


# %%
contrasts = {'3T_T1w': '3 T-like T1w', 'IR_T1w': 'IR-T1w', 'T1w': 'PDw', 'T2w': 'T2w'}
files = {file.stem: file for file in dataset.files}


def load_series(acceleration: int) -> mr2.data.KData:
    """Load the four contrasts in the same order for each acceleration."""
    scans = [dataset.load(files[f'{prefix}_TSE_underS_R{acceleration}']) for prefix in contrasts]
    return scans[0].concatenate(*scans[1:], dim=0)


kdata = load_series(2)
labels = contrasts.values()

# %% [markdown]
# ## Recover the sampling pattern
#
# The noise-corrected files store a full Cartesian grid. Missing readouts
# have norms below $10^{-12}$, while acquired readouts have norms above
# $0.7$ in these four files. We use a threshold between the two ranges.
# This convention is specific to these files. We checked the masks against
# the acquired line indices in the corresponding uncorrected scans.
#
# The acquisition operator $A=MF$ combines the 3D Fourier transform $F$
# with the measured sampling mask $M$. Applying the mask in the forward
# model prevents the solver from fitting the zeros in the missing lines.
# The adjoint $A^H y$ gives the zero-filled reconstruction for each contrast.

# %%
mask = torch.linalg.vector_norm(kdata.data, dim=-1, keepdim=True) > 1e-6
acquisition = mask * mr2.operators.FourierOp.from_kdata(kdata)
(zero_filled,) = acquisition.H(kdata.data)

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show sampling plot code"}
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 4, figsize=(11, 2), layout='constrained')
for axis, label, pattern in zip(axes, labels, mask, strict=True):
    axis.imshow(pattern[0, :, :, 0], cmap='gray', interpolation='nearest')
    axis.set(title=label, xlabel='$k_y$')
axes[0].set_ylabel('$k_z$')
plt.show()

# %% [markdown]
# The white points mark acquired readouts. All four scans cover the center
# of k-space densely. The outer regions show different gaps in each scan.
#
# ## Reconstruct the four contrasts jointly
#
# For each patch $p$ we arrange the complex voxel values in a matrix $M_p x$
# with one row per pixel and one column per contrast. If a patch contains
# one tissue and only its amplitude varies, its rows are multiples of one
# another. Patches crossing tissue boundaries can require several independent
# contrast patterns.
#
# We use primal-dual hybrid gradient (PDHG) to reconstruct the image series
# $x$ from the acquired data $y$ by solving
#
# $$\min_x \tfrac12\|Ax-y\|_2^2 + \lambda\sum_p\|M_p x\|_*.$$
#
# The nuclear norm $\|\cdot\|_*$ sums the singular values. Penalizing it
# favors a few shared contrast patterns in each patch. We group contrasts
# with ``series_dim=0`` and use overlapping 2D patches within each plane.
# The Fourier transform still acts on the entire 3D volume. We reconstruct
# the single receive channel directly, so we set ``csm=None``.

# %%
reconstruction = mr2.algorithms.reconstruction.LowRankReconstruction(
    fourier_op=acquisition,
    csm=None,
    series_dim=0,
    patch_size=(12, 12),
    stride=(8, 8),
    regularization_weight=0.24,
    max_iterations=32,
)
llr = reconstruction(kdata).data

# %% [markdown]
# ## Compare with the separately acquired scans
#
# We now load the $R=1$ data and reconstruct them with the adjoint Fourier
# transform. Both acquisitions contain noise and the participant may have
# moved between scans. The reference therefore shows how the anatomy appears
# in a longer acquisition, without providing an exact ground truth.

# %%
full = load_series(1)
(reference,) = mr2.operators.FourierOp.from_kdata(full).H(full.data)

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show comparison plot code"}
plane = 31
fig, axes = plt.subplots(3, 4, figsize=(11, 9), layout='constrained')
for column, label in enumerate(labels):
    axes[0, column].set_title(label)
    vmax = float(reference[column, 0, plane].abs().quantile(0.995))
    for row, image in enumerate((zero_filled, llr, reference)):
        axis = axes[row, column]
        axis.imshow(image[column, 0, plane].abs().rot90(), cmap='gray', vmin=0, vmax=vmax)
        axis.set(xticks=[], yticks=[])
for axis, title in zip(axes[:, 0], ('Zero-filled (R = 2)', 'LLR (R = 2)', 'Reference (R = 1)'), strict=True):
    axis.set_ylabel(title)
plt.show()

# %% [markdown]
# Each column uses the same intensity scale across all three rows.
# In the zero-filled T2-weighted image, signal from the head folds into
# the background. LLR reduces this aliasing, although some streaks remain.
# The fluid in the ventricles stays bright in the T2-weighted image and
# dark in the 3 T-like T1-weighted image. Sharing local structure still
# allows the contrasts to differ.
#
# ### Next steps
#
# Try changing the regularization weight. How does it affect the background
# and fine structures? To try a single global matrix, omit both ``patch_size``
# and ``stride``. Retune the weight when changing patch size or overlap
# because the penalty sums over patches.
