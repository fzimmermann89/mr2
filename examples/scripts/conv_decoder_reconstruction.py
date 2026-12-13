# %% [markdown]
# # Untrained reconstruction with a convolutional decoder
#
# Here, we reconstruct a knee MRI slice from undersampled Cartesian k-space with
# an untrained network, following the ConvDecoder approach of
# [Darestani and Heckel](https://doi.org/10.1109/TCI.2021.3097596).
# We fit `~mr2.nn.nets.ConvDecoder` $G_\theta$ to a single measurement $y$,
# without a training dataset. With acquisition operator $A$ and a fixed random
# input $z$, we solve
#
# $$\min_\theta \|A G_\theta(z)-y\|_2^2.$$
#
# Many images agree with the acquired k-space lines, so the data fidelity alone
# does not determine the missing frequencies. Here, the regularization comes from
# the architecture. The decoder builds the image from a small latent tensor by
# repeated upsampling and convolution, with filters shared across the image.
# This couples neighboring pixels: spatially coherent structure is fitted within
# few updates, whereas aliasing and noise are fitted slowly. The number of
# updates therefore acts as the regularization parameter.
#
# We use a public single-coil acquisition from the
# [i3M A4IM dataset](https://doi.org/10.5281/zenodo.20700288)
# by Borreguero, Fernández-García and Alonso (CC BY 4.0).
# The example downloads one 24 MB subject archive and fits a 120 x 160 slice on CPU.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download and setup details"}
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch
import zenodo_get

# Two CPU threads avoid excessive overhead for the small convolutions used below.
torch.set_num_threads(2)

# Keep the archive and extracted raw file in a temporary directory.
tmp = tempfile.TemporaryDirectory()
data_folder = Path(tmp.name)
zenodo_get.download(
    record='20700288',
    file_glob='Subject 1.zip',
    output_dir=data_folder,
    retry_attempts=5,
    access_token=os.environ.get('ZENODO_TOKEN'),
)
raw_name = 'Subject 1/Qualitative protocol/Subject1-LeftKnee/ismrmrd/Subject1-LeftKnee-PD (684).h5'
raw_path = data_folder / 'knee_pd.h5'
with ZipFile(data_folder / 'Subject 1.zip') as archive:
    raw_path.write_bytes(archive.read(raw_name))

# %% [markdown]
# ## Load one measured knee slice
#
# We load the proton-density-weighted left-knee acquisition from subject 1,
# acquired at 72 mT. We reconstruct the fully sampled volume with its Cartesian
# Fourier operator and select the central slice. Its tensor layout is
# ``(other, coils, z, y, x) = (1, 1, 1, 120, 160)``.
#
# This complex single-coil image is our reference. It is a measured image and
# still contains the noise of the acquisition.

# %%
import mr2
import torch

kdata = mr2.data.KData.from_file(raw_path, mr2.data.traj_calculators.KTrajectoryCartesian())
source_fourier = mr2.operators.FourierOp.from_kdata(kdata)
(source_volume,) = source_fourier.H(kdata.data)
reference = source_volume[:, :, 16:17]
height, width = reference.shape[-2:]

# %% [markdown]
# ## Undersample the slice
#
# We undersample retrospectively: we Fourier transform the reference slice and
# keep 16 central phase-encode lines and a random half of all lines. The
# acquisition operator $A=MF$ combines the Fourier transform $F$ and the binary
# mask $M$. We compose both operators with ``@`` and unpack their output tuples.
#
# The adjoint $A^H$, available as ``.H``, sets the missing lines to zero and
# applies the inverse Fourier transform. This zero-filled image is our baseline.
# It does not invert the acquisition, and the missing lines appear as aliasing
# along the phase-encode direction.
#
# We divide all data by the RMS of the zero-filled image, which keeps the
# fitting problem near unit intensity and does not require the reference.

# %%
torch.manual_seed(7)
mask = torch.zeros(1, 1, 1, height, 1)
mask[..., torch.randperm(height)[: height // 2], :] = 1
mask[..., height // 2 - 8 : height // 2 + 8, :] = 1
fourier = mr2.operators.FastFourierOp(dim=(-2, -1))
sampling = mr2.operators.CartesianMaskingOp(mask)
acquisition = sampling @ fourier
(measurement,) = acquisition(reference)
(zero_filled,) = acquisition.H(measurement)

scale = zero_filled.abs().square().mean().sqrt()
measurement = measurement / scale
zero_filled = zero_filled / scale
reference = reference / scale
acquired_samples = mask.sum() * width

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show sampling plot details"}
import matplotlib.pyplot as plt

fig, axis = plt.subplots(figsize=(6, 3))
axis.imshow(mask[0, 0, 0].expand(-1, width), cmap='gray', aspect='auto', vmin=0, vmax=1)
axis.set(
    xlabel='Readout samples',
    ylabel='Phase-encode lines',
    title=f'{int(mask.sum())}/{height} lines acquired (R = {height / float(mask.sum()):.2f})',
)
plt.show()

# %% [markdown]
# ## Set up the decoder
#
# `~mr2.nn.nets.ConvDecoder` takes real tensors with layout
# ``(batch, channels, height, width)``. We use 32 features and three upsampling
# stages, starting from a latent input of 8 x 10 pixels.
# `~mr2.nn.ComplexAsChannel` combines the two real output channels into one
# complex channel. Adding a singleton z axis gives the MRtwo image layout used
# above. The network modules return tensors, whereas the acquisition operator
# returns a tuple.
#
# We draw the latent input once and optimize only the network parameters with Adam.

# %%
decoder = mr2.nn.ComplexAsChannel(
    mr2.nn.nets.ConvDecoder(
        n_dim=2,
        n_channels_in=32,
        n_channels_out=2,
        output_shape=(height, width),
        n_features=32,
        n_levels=3,
    )
)
latent = torch.rand(1, 32, 8, 10)
optimizer = torch.optim.Adam(decoder.parameters(), lr=0.005)

# %% [markdown]
# ## Reconstruct the image
#
# The loss is the squared residual on the acquired samples. After each update,
# we record it together with the relative error of the complex image,
# $\|x-x_\mathrm{ref}\|_2/\|x_\mathrm{ref}\|_2$ (NRMSE). The reference enters
# only this evaluation, not the loss. The first entry of each trace belongs to
# the initial prediction before any update. We keep the images after 300 and
# 1000 updates.


# %%
def nrmse(image: torch.Tensor) -> float:
    """Relative error of the complex image with respect to the reference."""
    return float(torch.linalg.vector_norm(image - reference) / torch.linalg.vector_norm(reference))


n_updates = 1000
fidelity_history, error_history, snapshots = [], [], {}
for update in range(n_updates + 1):
    image = decoder(latent).unsqueeze(-3)
    (prediction,) = acquisition(image)
    loss = (prediction - measurement).abs().square().sum() / acquired_samples
    fidelity_history.append(loss.item())
    error_history.append(nrmse(image.detach()))
    if update in (3 * n_updates // 10, n_updates):
        snapshots[update] = image.detach()
    if update < n_updates:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# %% [markdown]
# ## Compare the reconstructions
#
# We plot the data fidelity and the image error against the number of updates,
# and show the magnitude images on a common intensity scale with their NRMSE.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show plotting details"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3), constrained_layout=True)
axes[0].semilogy(fidelity_history)
axes[0].set(xlabel='Adam updates', ylabel='Mean squared acquired residual')
axes[1].plot(error_history)
axes[1].set(xlabel='Adam updates', ylabel='NRMSE')
for axis in axes:
    for update in snapshots:
        axis.axvline(update, color='tab:orange', linestyle='--')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(9, 7), constrained_layout=True)
vmax = float(reference.abs().quantile(0.995))
images = {'Measured reference': reference, 'Zero-filled adjoint': zero_filled}
images |= {f'Decoder: {update} updates': image for update, image in snapshots.items()}
for axis, (title, image) in zip(axes.flat, images.items(), strict=True):
    axis.imshow(image.squeeze().abs(), cmap='gray', vmin=0, vmax=vmax)
    axis.set_title(f'{title}\nNRMSE = {nrmse(image):.3f}')
    axis.axis('off')
plt.show()

# %% [markdown]
# The zero-filled image shows aliasing as ripples outside the knee and streaks
# across it. The decoder suppresses most of this aliasing. With the default
# settings, it has recovered the outline and the large structures after 300
# updates, but the image is still smooth. After 1000 updates, the tissue
# boundaries are sharper, but fine detail inside the joint remains blurred
# compared with the reference. The NRMSE is about 0.23 for the zero-filled
# image, 0.19 after 300 updates and 0.16 after 1000 updates.
#
# Between 300 and 1000 updates, the data fidelity decreases by more than half,
# whereas the image error decreases by only about 15 %. The residual on the
# acquired lines therefore says little about the missing lines.
#
# ```{note}
# The NRMSE is lower after 1000 than after 300 updates, so this run does not
# show overfitting. The reference shares its noise with the measurement,
# which makes fitting the acquired noise lower this error. For a new scan
# without a reference, choose the number of updates using held-out k-space
# lines or a noise estimate.
# ```

# %% [markdown]
# ## Next steps
#
# Change the number of updates, the number of features or the sampling mask to
# see how they affect the image. With only 100 updates, for example, the decoder
# image still has a higher error than the zero-filled image. For measured
# `~mr2.data.KData`,
# `~mr2.algorithms.reconstruction.ConvDecoderReconstruction` sets up the
# acquisition operator and the intensity scaling, uses a larger network by
# default and accepts a callback for stopping. For reconstructions with explicit
# regularization, see <project:tv_minimization_reconstruction_pdhg.ipynb> and
# <project:pgd_wavelet_reconstruction.ipynb>.
