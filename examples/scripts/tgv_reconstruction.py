# %% [markdown]
# # MRI reconstruction with second-order total generalized variation (TGV)
#
# Total variation (TV) penalizes every change in intensity. In regions where
# the signal varies smoothly, TV can produce flat patches separated by abrupt
# steps. This effect is called staircasing. Second-order total generalized
# variation (TGV) [[Knoll et al. 2011](https://doi.org/10.1002/mrm.22595)]
# allows a locally constant slope while still penalizing noise.
#
# We compare TV and TGV on a proton-density-weighted knee scan acquired at
# 72 mT. We use the [i3M A4IM dataset](https://doi.org/10.5281/zenodo.20700288)
# by Borreguero, Fernández-García and Alonso (CC BY 4.0).
# This CPU example downloads a 24 MB subject archive on the first run.

# %% [markdown]
# ## Load a measured knee slice
#
# We select the left knee of the first participant. The scan is a fully sampled
# single-coil Cartesian volume. We use the acquired data with their original
# noise and sampling pattern.

# %%
import mr2
import torch
from mr2.phantoms import a4im_lowfield

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show download details"}
path = a4im_lowfield.download_i3m(subjects=1)

# %%
dataset = a4im_lowfield.I3MDataset(path / 'Subject 1', acquisition='pdw')
kdata = dataset[0]  # Left knee

# %% [markdown]
# The inverse Fourier transform along $k_z$ separates the slices while
# keeping the two in-plane directions in k-space. We select the central
# slice and apply the 2D adjoint to obtain the unregularized image.
# We scale both the data and the image by the same intensity percentile
# so that the regularization weights refer to normalized intensities.

# %%
(slices,) = mr2.operators.FastFourierOp(dim=(-3,)).H(kdata.data)
data = slices[0, 0, slices.shape[-3] // 2]
fourier = mr2.operators.FastFourierOp(dim=(-2, -1))
(noisy,) = fourier.H(data)
scale = noisy.abs().quantile(0.995)
data = data / scale
noisy = noisy / scale

# %% [markdown]
# ## Start with isotropic TV
#
# We reconstruct the image $u$ from the noisy k-space data $b$ by minimizing
#
# $$\tfrac12\|Fu-b\|_2^2 + \alpha_1\|\nabla u\|_{2,1}.$$
#
# Here $F$ is the orthonormal Fourier transform and $\alpha_1$ controls
# how strongly we penalize the gradient. We keep $F$ in the data term
# so we can later replace it with an undersampled acquisition operator.
# `~mr2.operators.FiniteDifferenceOp` stacks the two spatial derivatives
# along a new first axis. `~mr2.operators.functionals.L21Norm` with
# ``group_dim=0`` takes the length of this vector at each pixel and sums
# those lengths over the image.
#
# We use the primal-dual hybrid gradient algorithm
# (`~mr2.algorithms.optimizers.pdhg`) to minimize $f(Ku)+g(u)$.
# Here ``%`` stacks the operators so that $Ku=(Fu,\nabla u)$.
# We use ``|`` to apply one functional to each output and add their values.
# Both terms are part of $f$, so $g=0$. See the
# <project:tv_minimization_reconstruction_pdhg.ipynb> example for the splitting.

# %%
gradient = mr2.operators.FiniteDifferenceOp(dim=(-2, -1), mode='forward')
fidelity = 0.5 * mr2.operators.functionals.L2NormSquared(target=data)
first_order = mr2.operators.functionals.L21Norm(group_dim=0, weight=0.045)
(tv,) = mr2.algorithms.optimizers.pdhg(
    f=fidelity | first_order,
    g=None,
    operator=fourier % gradient,
    initial_values=(noisy,),
    primal_stepsize=0.2,
    dual_stepsize=0.2,
    max_iterations=500,
)

# %% [markdown]
# ## Let the slope vary
#
# TGV introduces a vector field $v$ with two components per pixel. We now
# minimize over both $u$ and $v$:
#
# $$\tfrac12\|Fu-b\|_2^2 + \alpha_1\|\nabla u-v\|_{2,1}
#    + \alpha_0\|E v\|_{2,1}, \qquad E v=\tfrac12(\nabla v+(\nabla v)^T).$$
#
# The weight $\alpha_0$ controls how strongly we penalize changes in $v$.
# On the interior of a ramp, $v$ can match the constant gradient. Both
# penalties then vanish. At a sharp edge, the first term in the regularizer
# allows the image gradient to depart from the slowly varying field.
# Setting $v=0$ everywhere would recover the TV objective.
#
# We use `~mr2.operators.LinearOperatorMatrix` to combine the operators:
#
# $$K\begin{pmatrix}u\\v\end{pmatrix} =
# \begin{pmatrix}F & 0 \\ \nabla & -I \\ 0 & E\end{pmatrix}
# \begin{pmatrix}u\\v\end{pmatrix} =
# \begin{pmatrix}Fu\\ \nabla u-v\\ Ev\end{pmatrix}.$$
#
# `~mr2.operators.SymmetrizedGradientOp` returns a
# $2\times2$ matrix at each pixel, so we group both leading axes to compute
# its Frobenius norm. We use forward differences for the image and backward
# differences for the field, with zero padding at the image boundary.

# %%
symmetric = mr2.operators.SymmetrizedGradientOp(dim=(-2, -1), mode='backward')
zero = mr2.operators.ZeroOp()
operator = mr2.operators.LinearOperatorMatrix(
    (
        (fourier, zero),
        (gradient, -mr2.operators.IdentityOp()),
        (zero, symmetric),
    )
)
second_order = mr2.operators.functionals.L21Norm(group_dim=(0, 1), weight=0.09)

# %% [markdown]
# We start with the same noisy image and a zero field. We keep the first
# weight and the iteration budget fixed to isolate the change in the model.
#
# ```{note}
# A sufficient condition for PDHG convergence is $\tau\sigma\|K\|^2<1$. Here $F$ has norm one and each
# 2D difference operator has norm at most $\sqrt{8}$. Symmetrizing cannot
# increase that norm. Using $\|a-b\|^2\leq 2\|a\|^2+2\|b\|^2$ in the
# middle row gives $\|K(u,v)\|^2\leq17\|u\|^2+10\|v\|^2$.
# Steps of $0.2$ therefore satisfy the condition for both problems.
# ```

# %%
field = torch.zeros_like(gradient(noisy)[0])
tgv, _ = mr2.algorithms.optimizers.pdhg(
    f=fidelity | first_order | second_order,
    g=None,
    operator=operator,
    initial_values=(noisy, field),
    primal_stepsize=0.2,
    dual_stepsize=0.2,
    max_iterations=500,
)

# %% [markdown]
# ## Compare the reconstructions
#
# The top row shows the full slice. The bottom row enlarges the area marked
# in the first image. We display all six magnitude images on the same scale.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show plotting code"}
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout='constrained')
for column, image, title in zip(axes.T, (noisy, tv, tgv), ('Inverse FFT', 'TV', 'TGV'), strict=True):
    column[0].set_title(title)
    for axis, view in zip(column, (image, image[30:78, 60:124]), strict=True):
        axis.imshow(view.abs(), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axis.set_axis_off()
axes[0, 0].add_patch(Rectangle((59.5, 29.5), 64, 48, edgecolor='orange', fill=False))
plt.show()

# %% [markdown]
# Look at the bright region on the right of the crop. Both reconstructions
# reduce the grain visible in the inverse FFT. TV leaves small patches of
# nearly uniform intensity, while TGV gives a smoother transition. Now
# compare the thin dark lines near the center. Smoothing can also obscure
# detail. Without a noise-free reference, we cannot tell which reconstruction
# better preserves the underlying signal.
#
# ### Next steps
#
# Reduce the weight on $Ev$ and run the TGV reconstruction again. As the
# field becomes freer to follow the image gradient, where does noise reappear?
