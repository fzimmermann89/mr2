# %% [markdown]
# # MoDL-style reconstruction with a small CNN
#
# MoDL [[Aggarwal et al. 2019](https://doi.org/10.1109/TMI.2018.2865356)]
# reconstructs undersampled data by alternating a learned denoiser with a
# data-consistency step and training both end to end. The network only has to
# remove artifacts, while the acquisition model keeps the image consistent with
# the measured k-space data.
#
# We train a small version with a convolutional neural network (CNN) and
# conjugate-gradient data consistency on simulated BrainWeb images.
# Training takes 400 updates on CPU and needs a 4 MB download.

# %% [markdown]
# ## Create images and simulate undersampled k-space data
#
# We use the T1-weighted, 1 mm [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/selection_normal.html)
# volume without noise or intensity non-uniformity. We pad and resize the
# slices to 96 x 96 pixels, normalize their magnitudes and add a smooth phase.
# Eight axial slices are used for training and two higher slices for evaluation.
# Both sets come from the same simulated brain.
#
# For this toy single-coil acquisition, the tensors have shape
# ``(batch, coils=1, z=1, y, x)``. The forward model $A=MF$ combines a centered,
# orthonormal Fourier transform with a mask that keeps every fourth
# phase-encoding line and four central lines. Unsampled entries remain zero.

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show BrainWeb download and preparation"}
import gzip

import numpy as np
import requests
import torch
from torch.nn import functional

torch.manual_seed(7)
torch.set_num_threads(2)  # Avoid thread overhead for these tiny convolutions.

# BrainWeb raw-byte volumes have axes (z, y, x) and shape (181, 217, 181).
response = requests.get(
    'https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1',
    params={
        'do_download_alias': 'T1 ICBM normal 1mm pn0 rf0',  # typos: ignore
        'format_value': 'raw_byte',
        'zip_value': 'gnuzip',
        'download_for_real': '[Start download!]',
    },
    timeout=60,
)
response.raise_for_status()
volume = torch.from_numpy(
    np.frombuffer(gzip.decompress(response.content), dtype=np.uint8).copy().reshape(181, 217, 181)
)

size = 96
slice_indices = [50, 58, 66, 74, 82, 90, 98, 106, 120, 128]
magnitude = volume[slice_indices, None].float()
magnitude = functional.pad(magnitude, (18, 18, 0, 0))
magnitude = functional.interpolate(magnitude, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
magnitude /= magnitude.amax(dim=(-2, -1), keepdim=True)
y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing='ij')
phase_slopes = 0.6 * torch.rand(len(slice_indices), 2, 1, 1)
phase = phase_slopes[:, :1] * x + phase_slopes[:, 1:] * y
truth = (magnitude * torch.exp(1j * phase)).unsqueeze(-3)
train_truth, test_truth = truth[:8], truth[8:]

# %%
import mr2

mask = torch.zeros(1, 1, 1, size, 1)
mask[..., ::4, :] = 1
mask[..., size // 2 - 2 : size // 2 + 2, :] = 1
acquisition = mask * mr2.operators.FastFourierOp(dim=(-2, -1))
(measured,) = acquisition(truth)
train_data, test_data = measured[:8], measured[8:]
(adjoint,) = acquisition.H(test_data)
print(f'Sampled phase-encoding lines: {int(mask.sum())}/{size}')

# %% [markdown]
# ## Denoising followed by data consistency
#
# Starting from the adjoint image $x_0=A^H b$, we alternate denoising and
# data consistency for three iterations:
#
# $$z_k = D_\theta(x_k),$$
#
# $$(A^H A + \lambda I)x_{k+1} = A^H b + \lambda z_k.$$
#
# The second equation gives the minimizer of
# $\|Ax-b\|_2^2+\lambda\|x-z_k\|_2^2$. For our masked orthonormal Fourier
# transform it acts on each k-space sample separately. Measured samples become
# $(b+\lambda Fz_k)/(1+\lambda)$, a blend of the measurement and the denoised
# prediction. Unmeasured samples are taken from the denoiser. A small $\lambda$
# trusts the measurements, a large $\lambda$ follows the denoised image.
#
# `~mr2.nn.data_consistency.ConjugateGradientDC` solves this equation for any
# linear acquisition operator and computes gradients by implicit
# differentiation, without storing the conjugate-gradient iterations. Its
# trainable parameter ``log_weight`` gives
# $\lambda=\exp(\mathrm{log\_weight})>0$.
#
# We use a residual denoiser $D_\theta(x)=x+N_\theta(x)$ with a
# `~mr2.nn.nets.BasicCNN`. Removing the singleton z axis gives complex images
# of shape ``(batch, 1, y, x)``. `~mr2.nn.ComplexAsChannel` splits the complex
# channel into real and imaginary channels, so the CNN sees ``(batch, 2, y, x)``,
# and converts the output back to complex values. We restore z before data
# consistency.
#
# The CNN and regularization weight are shared across iterations. Unshared
# iterations would each have their own CNN and data-consistency module.


# %%
class TinyMoDL(torch.nn.Module):
    """Three shared denoising and data-consistency steps."""

    def __init__(self):
        """Create the shared CNN and positive regularization weight."""
        super().__init__()
        self.correction = mr2.nn.ComplexAsChannel(
            mr2.nn.nets.BasicCNN(n_dim=2, n_channels_in=2, n_channels_out=2, n_features=(8, 8))
        )
        self.dc = mr2.nn.data_consistency.ConjugateGradientDC(0.1)

    def forward(self, data: torch.Tensor, acquisition: mr2.operators.LinearOperator) -> torch.Tensor:
        """Reconstruct masked k-space tensors."""
        (image,) = acquisition.H(data)
        for _ in range(3):
            network_image = image.squeeze(-3)
            denoised = (network_image + self.correction(network_image)).unsqueeze(-3)
            # DC supports composed linear operators; its overloads currently name only FourierOp.
            image = self.dc(denoised, data, acquisition)  # type: ignore[call-overload]
        return image


model = TinyMoDL()

# %% [markdown]
# ## Train the reconstruction network
#
# We minimize the complex MSE, $\operatorname{mean}|x-x_{\mathrm{true}}|^2$,
# using the `~mr2.operators.functionals.MSE` functional. Adam updates the CNN
# and regularization weight together.

# %%
mse = mr2.operators.functionals.MSE(train_truth)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for _ in range(400):
    optimizer.zero_grad()
    prediction = model(train_data, acquisition)
    (loss,) = mse(prediction)
    loss.backward()
    optimizer.step()

# %% [markdown]
# ## Compare with the adjoint reconstruction
#
# We reconstruct the two held-out slices and compare with the adjoint
# reconstruction. The mean absolute magnitude error covers both slices, the
# figure shows the first one. Its second row shows magnitude errors relative to
# the reference. Magnitudes and errors each use a shared color scale.

# %%
with torch.no_grad():
    reconstruction = model(test_data, acquisition)
error_adjoint, error_unrolled = ((image.abs() - test_truth.abs()).abs() for image in (adjoint, reconstruction))
print(f'Learned regularization weight: {model.dc.log_weight.exp().item():.2f}')
print(f'Held-out magnitude MAE: adjoint {error_adjoint.mean():.3f}, unrolled {error_unrolled.mean():.3f}')

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show plotting code"}
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(9, 6), constrained_layout=True)
for axis, image, title in zip(
    axes[0],
    [test_truth, adjoint, reconstruction],
    ['Reference magnitude', 'Adjoint magnitude', 'Unrolled magnitude'],
    strict=True,
):
    axis.imshow(image[0, 0, 0].abs().numpy(), cmap='gray', vmin=0, vmax=1)
    axis.set_title(title)
    axis.axis('off')
errors = [error[0, 0, 0] for error in (error_adjoint, error_unrolled)]
error_max = max(error.max().item() for error in errors)
axes[1, 0].axis('off')
for axis, error in zip(axes[1, 1:], errors, strict=True):
    plot = axis.imshow(error.numpy(), cmap='magma', vmin=0, vmax=error_max)
    axis.set_title('Magnitude error')
    axis.axis('off')
fig.colorbar(plot, ax=list(axes[1]), shrink=0.9, label='Absolute magnitude error')
plt.show()

# %% [markdown]
# ### Next steps
# Change the number of unrolled iterations or give each iteration its own CNN.
# You can also add noise to the simulated data and see how the learned
# regularization weight changes. The same regularized least-squares problem
# with a fixed reference image instead of a CNN is solved in
# <project:iterative_sense_reconstruction_with_regularization.ipynb>.
