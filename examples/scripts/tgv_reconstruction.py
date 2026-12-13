# %% [markdown]
# # MRI reconstruction with second-order total generalized variation (TGV)
#
# Total variation (TV) penalizes every change in intensity. On a smooth ramp,
# it can turn a gradual slope into a series of flat steps. This effect is
# called staircasing. Second-order total generalized variation (TGV)
# [[Knoll et al. 2011](https://doi.org/10.1002/mrm.22595)] allows a locally
# constant slope while still penalizing noise.
#
# We compare TV and TGV on the same noisy, fully sampled single-coil data.
# Full sampling lets us study staircasing without aliasing. This example
# runs on CPU and requires no data download.

# %% [markdown]
# ## Simulate a ramp and a sharp edge
#
# The intensity inside an ellipse increases from left to right. A bright disk
# interrupts the ramp. We add complex Gaussian noise in k-space and apply the
# adjoint of the orthonormal Fourier transform to obtain the noisy image.

# %%
import mr2
import torch

# %% tags=["hide-cell"] mystnb={"code_prompt_show": "Show phantom setup"}
size = 96
y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing='ij')
support = (x / 0.88) ** 2 + (y / 0.8) ** 2 < 1
disk = (x - 0.28) ** 2 + y**2 < 0.18**2
reference = (0.5 + 0.4 * x) * support + 0.28 * disk

# %%
fourier = mr2.operators.FastFourierOp(dim=(-2, -1))
(clean,) = fourier(reference.to(torch.complex64))
torch.manual_seed(8)
data = clean + 0.08 * torch.randn_like(clean)
(noisy,) = fourier.H(data)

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
first_order = mr2.operators.functionals.L21Norm(group_dim=0, weight=0.08)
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
second_order = mr2.operators.functionals.L21Norm(group_dim=(0, 1), weight=0.16)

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
# ## Inspect a line through the disk
#
# The dashed line marks the row used for the profiles. The images show
# magnitude, while the profiles use the real component because
# the simulated reference has zero phase. The relative errors include both
# real and imaginary components over the entire image.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show images and line profile code"}
import matplotlib.pyplot as plt

images = {'Reference': reference, 'Noisy': noisy, 'TV': tv, 'TGV': tgv}
fig, axes = plt.subplots(1, 4, figsize=(11, 3), layout='constrained')
row = size // 2
for axis, (label, image) in zip(axes, images.items(), strict=True):
    error = torch.linalg.vector_norm(image - reference) / torch.linalg.vector_norm(reference)
    axis.imshow(image.abs(), cmap='gray', vmin=0, vmax=1)
    axis.set_title(label if label == 'Reference' else f'{label}\nRelative error {error:.3f}')
    axis.set_axis_off()
axes[0].axhline(row, color='tab:orange', linestyle='--')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout='constrained')
for axis, limits, title in zip(axes, ((0, size - 1), (12, 45)), ('Central row', 'Detail of the ramp'), strict=True):
    axis.plot(reference[row], 'k--', label='Reference')
    axis.plot(tv[row].real, label='TV')
    axis.plot(tgv[row].real, label='TGV')
    axis.set(xlabel='Column', xlim=limits, title=title)
axes[0].set_ylabel('Real component')
axes[0].legend()
axes[1].set_ylim(0.15, 0.55)
plt.show()

# %% [markdown]
# In the enlarged profile, TV produces short plateaus separated by jumps.
# TGV follows the slope more smoothly. The whole-image errors are close
# after 500 iterations. They include the flat background and depend on
# the iteration count, so they tell us little about staircasing on the ramp.
#
# ### Next steps
#
# Try reducing the weight on $Ev$. As it becomes cheaper for $v$ to follow
# the image gradient, how much noise returns to the ramp?
