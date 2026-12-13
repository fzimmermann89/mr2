# %% [markdown]
# # Locally low-rank reconstruction of a multi-echo series
#
# Here we use `~mr2.algorithms.reconstruction.LowRankReconstruction` to
# reconstruct eight spin echoes jointly. The anatomy stays in place while
# the signal decays. By sampling different phase-encoding lines at each
# echo, we can use information from one echo to reconstruct another.
#
# We use locally low-rank (LLR) regularization
# [[Trzasko and Manduca 2011](https://archive.ismrm.org/2011/4371.html)].
# This single-coil example runs on CPU and generates its own data.

# %% [markdown]
# ## Simulate three tissues
#
# We assign each region an amplitude $M_0$ and a relaxation time $T_2$.
# The signal at echo time $t$ is $M_0\exp(-t/T_2)$. The large disk decays
# slowly and the small disk decays quickly. We use this signal model only
# to generate the reference images. Both echo times and $T_2$ are in seconds.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show phantom setup"}
import torch

torch.manual_seed(7)
size = 64
y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing='ij')
support = (x / 0.8) ** 2 + (y / 0.9) ** 2 < 1
disk = (x + 0.3) ** 2 + y**2 < 0.24**2
small = (x - 0.3) ** 2 + (y - 0.15) ** 2 < 0.16**2
m0 = 0.8 * support + 0.2 * disk - 0.15 * small
t2 = 0.07 + 0.08 * disk - 0.04 * small

# %%
import mr2

echo_times = torch.linspace(0.01, 0.15, 8)
model = mr2.operators.models.MonoExponentialDecay(echo_times)
(reference,) = model(m0, t2)
# Insert singleton coil and z axes to obtain (echo, coil, z, y, x).
reference = reference[:, None, None].to(torch.complex64)

# %% [markdown]
# ## Sample different lines at each echo
#
# We draw 20 lines per echo and include the six central lines in every mask.
# These sets can overlap. The mask broadcasts along the readout axis.
# For each echo the acquisition operator $A=MF$ combines the Fourier
# transform $F$ and the mask $M$. Applying $A^H$ to the measured k-space
# data $y$ gives the zero-filled reconstruction.

# %%
mask = torch.zeros(len(echo_times), 1, 1, size, 1)
for lines in mask:
    lines[..., torch.randperm(size)[:20], :] = 1
mask[..., size // 2 - 3 : size // 2 + 3, :] = 1
acquisition = mask * mr2.operators.FastFourierOp(dim=(-2, -1))
(measured,) = acquisition(reference)
(adjoint,) = acquisition.H(measured)

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show sampling plot code"}
import matplotlib.pyplot as plt

fig, axis = plt.subplots(figsize=(8, 2), layout='constrained')
axis.imshow(mask[:, 0, 0, :, 0], cmap='gray', aspect='auto', interpolation='nearest')
axis.set(xlabel='Phase-encoding line', ylabel='Echo index', title='Acquired lines in white')
plt.show()

# %% [markdown]
# We store the measurements on the full Cartesian grid in a
# `~mr2.data.KData` object. We pass the masked Fourier operator to the
# reconstruction explicitly so that missing samples contribute nothing to the loss.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show Cartesian grid and header"}
matrix = mr2.data.SpatialDimension(z=1, y=size, x=size)
fov = mr2.data.SpatialDimension(z=0.005, y=0.22, x=0.22)
header = mr2.data.KHeader(matrix, matrix, fov, fov)
trajectory = mr2.data.traj_calculators.KTrajectoryCartesian.fullysampled(matrix)
kdata = mr2.data.KData(header, measured, trajectory)

# %% [markdown]
# ## Share signal curves within each patch
#
# For each $8\times8$ patch, we form a matrix $M_p x$ with 64 rows (pixels)
# and eight columns (echoes). Each row is a decay curve. Within a single
# tissue the curves differ only in amplitude, so one curve spans all rows.
# A patch crossing a tissue boundary can need several curves.
#
# `~mr2.algorithms.reconstruction.LowRankReconstruction` uses primal-dual
# hybrid gradient (PDHG) to reconstruct the image series $x$ by solving
#
# $$\min_x \tfrac12\|Ax-y\|_2^2 + \lambda\sum_p\|M_p x\|_*.$$
#
# The nuclear norm $\|\cdot\|_*$ sums the singular values. Penalizing it
# favors a few shared curves per patch without specifying their shapes.
# We set ``series_dim=0`` to group echoes and move each patch by four pixels
# in both directions. An interior pixel therefore belongs to four patches.
# We set ``csm=None`` because we simulate a single coil with unit sensitivity.

# %%
recon = mr2.algorithms.reconstruction.LowRankReconstruction(
    fourier_op=acquisition,
    csm=None,
    series_dim=0,
    patch_size=(8, 8),
    stride=(4, 4),
    regularization_weight=0.005,
    max_iterations=80,
)
llr = recon(kdata).data

# %% [markdown]
# ## Compare the whole series and one pixel
#
# The relative error uses all eight complex images. The plots show magnitudes
# at three echo times on a common scale and the signal at one pixel inside
# the large disk.

# %%
for label, image in (('Zero-filled', adjoint), ('LLR', llr)):
    error = torch.linalg.vector_norm(image - reference) / torch.linalg.vector_norm(reference)
    print(f'{label} relative error: {error:.3f}')

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show image and decay plot code"}
images = {'Reference': reference, 'Zero-filled': adjoint, 'LLR': llr}
fig, axes = plt.subplots(3, 3, figsize=(7, 7), layout='constrained')
for row, (label, image) in enumerate(images.items()):
    for column, echo in enumerate((0, 3, 7)):
        axis = axes[row, column]
        axis.imshow(image[echo, 0, 0].abs(), cmap='gray', vmin=0, vmax=1)
        axis.set(xticks=[], yticks=[])
        if row == 0:
            axis.set_title(f'{1000 * echo_times[echo]:.0f} ms')
        if column == 0:
            axis.set_ylabel(label)
axes[0, 0].plot(22, 32, '+', color='tab:orange')
plt.show()

fig, axis = plt.subplots(figsize=(7, 3), layout='constrained')
for label, image in images.items():
    axis.plot(1000 * echo_times, image[:, 0, 0, 32, 22].abs(), '.-', label=label)
axis.set(xlabel='Echo time (ms)', ylabel='Magnitude at the marked pixel')
axis.legend()
plt.show()

# %% [markdown]
# At the marked pixel the zero-filled signal rises between the first two
# echoes. Each mask folds a different pattern of signal into that pixel.
# The LLR curve follows the decay more closely, although it still underestimates
# the first echo. LLR imposes no monotonicity constraint.
#
# ### Next steps
#
# Try setting ``mask = mask[:1]`` before constructing the acquisition operator
# to repeat the first mask at every echo. Which artifacts persist?
# To try a single global matrix, omit both ``patch_size`` and ``stride``.
# Retune the weight when changing patch size or overlap because the penalty
# sums over patches.
