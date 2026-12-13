# %% [markdown]
# # Training through qMRI parameter estimation
#
# In quantitative MRI we care about the parameter maps, not the images they are fitted
# to. A denoiser trained on the echo images treats all echo errors alike, although
# they affect the fitted $T_2$ very differently. It also needs noise-free echoes as
# targets, whereas reference maps may be available from a separate, slower measurement.
# A loss on the fitted maps avoids both problems, but its gradient has to pass
# through the fit. End-to-end approaches such as PINQI
# [[Zimmermann et al., 2024](https://doi.org/10.1109/TCI.2024.3388869)] train
# reconstruction networks in this way.
#
# Here we train a CNN to correct noisy echo images using a loss on the fitted
# $M_0$ and $T_2$ maps. The training chain is
#
# $$y \;\longrightarrow\; \widetilde y=y+f_\theta(y)
#   \;\longrightarrow\; (M_0^*,T_2^*) \;\longrightarrow\; L.$$
#
# The CNN uses neighboring pixels to correct the echoes. The parameter estimator
# then fits each voxel's decay curve, and the loss compares the fitted maps with
# their targets. A training step therefore propagates gradients through the
# estimator back to the CNN.
#
# We do this with two estimators that MRtwo can differentiate:
# `~mr2.operators.OptimizerOp`, which solves a nonlinear fit with L-BFGS, and
# `~mr2.operators.DifferentiableDictionaryMatchOp`, which refines a dictionary match.
# Both use the same mono-exponential signal model and train the same CNN architecture.

# %%
from collections.abc import Callable
from copy import deepcopy
from functools import partial

import matplotlib.pyplot as plt
import mr2
import torch
from cmap import Colormap

# Double precision keeps the L-BFGS line search and the backward solve accurate.
dtype = torch.float64
image_size = mr2.data.SpatialDimension(z=1, y=32, x=32)
echo_times = torch.linspace(0.01, 0.15, 8, dtype=dtype)
signal_model = mr2.operators.models.MonoExponentialDecay(echo_times)

# %% [markdown]
# ## Generate phantoms
#
# We simulate eight echoes using $q_t(M_0,T_2)=M_0\exp(-t/T_2)$, where $M_0$ is the
# amplitude at zero echo time and a longer $T_2$ gives a slower decay.
# Each phantom consists of three to twelve overlapping ellipses with random $M_0$
# and $T_2$ values on a random background.
#
# Training uses 32 phantoms with new Gaussian noise at each update. Validation
# uses 8 other phantoms with fixed noise. The noise level differs between phantoms.
# We work with echo images here, without simulating a k-space acquisition.


# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show phantom generation code"}
def make_phantoms(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate clean echoes and parameter maps with overlapping random ellipses."""
    rng = torch.Generator().manual_seed(seed)
    m0_maps, t2_maps = [], []
    for _ in range(count):
        m0 = torch.full((image_size.y, image_size.x), 0.55 + 0.85 * torch.rand((), generator=rng).item())
        t2 = torch.full_like(m0, 0.035 + 0.145 * torch.rand((), generator=rng).item())
        ellipse_count = int(torch.randint(3, 13, (), generator=rng))
        for center_x, center_y, radius_x, radius_y in torch.rand((ellipse_count, 4), generator=rng):
            ellipse = mr2.phantoms.EllipseParameters(
                center_x=0.8 * (center_x.item() - 0.5),
                center_y=0.8 * (center_y.item() - 0.5),
                radius_x=0.025 + 0.235 * radius_x.item(),
                radius_y=0.025 + 0.235 * radius_y.item(),
                intensity=1,
            )
            # Replace both parameter values inside this ellipse, including overlaps.
            mask = mr2.phantoms.EllipsePhantom([ellipse]).image_space(image_size).real.squeeze() > 0
            m0[mask] = 0.55 + 0.85 * torch.rand((), generator=rng).item()
            t2[mask] = 0.035 + 0.145 * torch.rand((), generator=rng).item()
        m0_maps.append(m0)
        t2_maps.append(t2)
    m0, t2 = torch.stack(m0_maps).to(dtype), torch.stack(t2_maps).to(dtype)
    # One model evaluation produces every echo for every voxel in the batch.
    (echoes,) = signal_model(m0, t2)  # (echo, phantom, y, x)
    return echoes, m0, t2


def add_noise(echoes: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Add Gaussian noise with a separate standard deviation for each phantom."""
    sigma = 0.015 + 0.03 * torch.rand((1, echoes.shape[1], 1, 1), generator=rng, dtype=dtype)
    return echoes + sigma * torch.randn(echoes.shape, generator=rng, dtype=dtype)


# %%
train_echoes, train_m0, train_t2 = make_phantoms(32, seed=7)
validation_echoes, validation_m0, validation_t2 = make_phantoms(8, seed=19)
validation_data = add_noise(validation_echoes, torch.Generator().manual_seed(20))

# %% [markdown]
# Here are four training phantoms, with $M_0$ in the first row and $T_2$ in the
# second row. We use the same color scales for all four phantoms.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show phantom plotting code"}
fig, axes = plt.subplots(2, 4, figsize=(10, 5), layout='constrained')
for index in range(4):
    m0_image = axes[0, index].imshow(train_m0[index], vmin=0.55, vmax=1.4, cmap='gray')
    t2_image = axes[1, index].imshow(1000 * train_t2[index], vmin=35, vmax=180, cmap=Colormap('navia').to_mpl())
    axes[0, index].set_title(f'Phantom {index + 1}')
    axes[0, index].set_axis_off()
    axes[1, index].set_axis_off()
fig.colorbar(m0_image, ax=list(axes[0]), label='$M_0$ (a.u.)', shrink=0.8)
fig.colorbar(t2_image, ax=list(axes[1]), label='$T_2$ (ms)', shrink=0.8)
plt.show()

# %% [markdown]
# ## Fit the parameters with L-BFGS
#
# `~mr2.operators.OptimizerOp` wraps an optimization problem as an operator: its
# inputs define the problem, and its outputs are the minimizer. Here the input is
# the corrected echo images $\widetilde y$ and the problem is a nonlinear
# least-squares fit, which we solve with L-BFGS.
#
# This inner objective measures agreement with the corrected echoes. It has no
# access to the target maps. The outer training loss, defined below, measures the
# parameter error and updates the CNN.
#
# `~mr2.operators.ConstraintsOp` maps unconstrained variables $u,v$ to
# $M_0\in(0.3,1.8)$ and $T_2\in(0.015,0.23)$ s using sigmoid transforms.
# The fit minimizes
#
# $$F(u,v;\widetilde y)=\tfrac12\operatorname{MSE}(q(C(u,v)),\widetilde y)
#     +\tfrac\alpha2\big(\operatorname{MSE}(u,0)+\operatorname{MSE}(v,0)\big).$$
#
# The small quadratic term keeps the problem well-posed where the signal carries
# little information about a parameter. It pulls the fit weakly towards the
# middle of the bounds.
#
# `~mr2.operators.OptimizerOp` needs two functions, and both receive the operator's
# inputs. The factory returns the objective to minimize. The initializer returns
# the starting values, here from a quick log-linear fit to the first four echoes.

# %%
constraints = mr2.operators.ConstraintsOp(bounds=((0.3, 1.8), (0.015, 0.23)))
constrained_model = signal_model @ constraints
alpha = torch.tensor(1.25e-4, dtype=dtype)


def objective_factory(observations: torch.Tensor, weight: torch.Tensor) -> mr2.operators.FunctionalType:
    """Build the nonlinear fitting objective for the corrected echoes."""
    # Apply C, evaluate the decay model, then compare predicted and corrected echoes.
    data_term = mr2.operators.functionals.MSE(observations) @ constrained_model
    # Each MSE acts on one unconstrained parameter map; | adds the two scalars.
    regularizer = weight * (mr2.operators.functionals.MSE() | mr2.operators.functionals.MSE())
    # Scaling by the number of voxels keeps the gradient per voxel independent of batch size.
    return (0.5 * observations[0].numel()) * (data_term + regularizer)


def initializer(observations: torch.Tensor, _weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize from a log-linear fit to the first four echoes."""
    # For a noise-free decay, log q = log M0 - t / T2: the slope gives T2, the intercept M0.
    times = echo_times[:4].reshape((-1,) + (1,) * (observations.ndim - 1))
    centered_times = times - times.mean()
    # This supplies a constant warm start; gradients come through the objective.
    log_signal = observations[:4].detach().clamp_min(1e-3).log()
    slope = (centered_times * log_signal).sum(0) / centered_times.square().sum()
    t2 = (-slope).clamp(1 / 0.21, 1 / 0.025).reciprocal()
    m0 = (log_signal.mean(0) + times.mean() / t2).exp().clamp(0.35, 1.75)
    u, v = constraints.inverse(m0, t2)
    return u, v


fit = mr2.operators.OptimizerOp(
    objective_factory,
    initializer,
    optimize=partial(
        mr2.algorithms.optimizers.lbfgs,
        max_iterations=30,
        max_evaluations=45,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
    ),
)


def lbfgs_parameters(observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate physical parameters with the differentiable L-BFGS layer."""
    # The optimizer returns unconstrained variables; convert them to physical units.
    u, v = fit(observations, alpha)
    m0, t2 = constraints(u, v)
    return m0, t2


# %% [markdown]
# ### How the gradient passes through the fit
#
# The forward pass runs L-BFGS. We could differentiate each of its updates, but this
# *unrolling* would store the graph of every iteration, and the gradient would depend
# on how the optimizer reached its result.
#
# `~mr2.operators.OptimizerOp` instead uses *implicit differentiation*. At the fitted
# solution $w^*=(u^*,v^*)$, the gradient of the objective is zero. If the echoes
# change slightly, the solution has to move such that this remains true. This
# condition alone determines the derivative of the solution, whichever optimizer
# found it:
#
# $$H^Tz=\nabla_w L,\qquad
# \nabla_{\widetilde y}L=-\left(
# \frac{\partial\nabla_w F}{\partial\widetilde y}\right)^Tz,
# \qquad H=\nabla_w^2F(w^*,\widetilde y).$$
#
# $\nabla_w L$ tells us how the outer loss changes with the fitted variables.
# Solving with the Hessian $H$ accounts for the curvature of the objective: where
# it is flat, the optimum moves easily and the fit is sensitive to its input. The
# mixed derivative then maps this sensitivity to the echoes.
#
# The initial values do not appear in these equations. The CNN receives gradients
# because its corrected echoes enter the objective, not because they provide a
# starting guess.
#
# ```{note}
# The backward pass solves the linear system with CG and Hessian-vector products,
# using its own stopping criteria. The result is only the gradient of the fit if
# the forward solve has reached a stationary point and the Hessian there is
# positive definite. It describes how this local solution moves, not jumps
# between different minima.
# ```

# %% [markdown]
# ## Estimate the parameters with dictionary matching
#
# Dictionary matching replaces the iterative fit by a lookup. We tabulate the signal
# for 96 $T_2$ values. `~mr2.operators.DifferentiableDictionaryMatchOp` finds the
# entry with the largest absolute normalized inner product with the measured decay.
# ``index_of_scaling_parameter=0`` marks $M_0$ as a scaling factor, so the dictionary
# needs unit amplitude only and $M_0$ follows from a projection.
#
# A lookup alone returns grid values and has no derivative. The operator therefore
# takes one Gauss-Newton step from the selected entry $p_k=(M_{0,k},T_{2,k})$,
# using the signal Jacobian $J_k$ stored with the dictionary:
#
# $$(J_k^T J_k)\Delta p=J_k^T(\widetilde y-q(p_k)),
#       \qquad p_{\mathrm{out}}=p_k+\Delta p.$$
#
# This gives continuous parameter values, and autograd can differentiate the step
# with the selected entry held fixed. The derivative is therefore local: it does not
# see that a different entry might be selected. Compared with L-BFGS, a single
# linearized step is much cheaper, but it enforces no bounds and need not reach the
# minimum of the nonlinear problem.

# %%
dictionary_match = mr2.operators.DifferentiableDictionaryMatchOp(signal_model, index_of_scaling_parameter=0)
t2_grid = torch.linspace(0.025, 0.22, 96, dtype=dtype)
# append computes dictionary signals and their derivatives once, before training.
dictionary_match.append(torch.ones_like(t2_grid), t2_grid)


# %% [markdown]
# ## Define the parameter loss
#
# We compare the fitted maps with their targets using MSE. Dividing the errors by
# the widths of the fitting ranges makes them dimensionless, so the units of $T_2$
# do not determine its weight relative to $M_0$.


# %%
def parameter_error(
    m0: torch.Tensor, t2: torch.Tensor, target_m0: torch.Tensor, target_t2: torch.Tensor
) -> torch.Tensor:
    """Normalize errors by the widths of the fitting ranges, then average their squares."""
    # The weight multiplies the difference before squaring. The widths are those of the bounds.
    (m0_error,) = mr2.operators.functionals.MSE(target_m0, weight=1 / (1.8 - 0.3))(m0)
    (t2_error,) = mr2.operators.functionals.MSE(target_t2, weight=1 / (0.23 - 0.015))(t2)
    return m0_error + t2_error


# %% [markdown]
# ## Define the CNN
#
# The CNN treats the eight echoes as channels and predicts an additive correction.
# The final convolution starts at zero, so the initial correction is zero.
# The signal model expects the echo axis first; we move it to the channel position
# for the CNN and move it back before fitting.
#
# We train separate copies of this network for the two estimators. Because we only
# supervise the maps, the CNN can also learn to compensate for a bias of the fit.
# The corrected echoes need not equal the noise-free signals.

# %%
with torch.random.fork_rng():
    torch.manual_seed(42)
    initial_cnn = torch.nn.Sequential(
        torch.nn.Conv2d(8, 16, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(16, 8, 3, padding=1),
    ).double()
with torch.no_grad():
    for parameter in initial_cnn[-1].parameters():
        parameter.zero_()


# %% [markdown]
# ## Train through a parameter estimator
#
# Each batch passes through the CNN and then the parameter estimator. The loss
# compares the fitted maps with the training targets. Calling ``backward`` sends
# gradients through the estimator to the CNN; Adam then updates the CNN weights.
# We shuffle the training phantoms and draw fresh noise each epoch. Both runs start
# from the same weights and see the same phantom order and noise.


# %%
def train(
    estimate: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]], epochs: int, batch_size: int = 1
) -> tuple[torch.nn.Module, list[float]]:
    """Train a copy of the CNN and record mean loss for each epoch."""
    cnn = deepcopy(initial_cnn)
    optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(100)
    losses = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for indices in torch.randperm(len(train_m0), generator=rng).split(batch_size):
            observations = add_noise(train_echoes[:, indices], rng)
            optimizer.zero_grad()
            # Correct the echoes, fit each voxel, then supervise the parameter maps.
            corrected = observations + cnn(observations.movedim(0, 1)).movedim(1, 0)
            m0, t2 = estimate(corrected)
            loss = parameter_error(m0, t2, train_m0[indices], train_t2[indices])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(indices)
        losses.append(epoch_loss / len(train_m0))
        print(f'Epoch {epoch + 1}: loss = {losses[-1]:.5f}')
    return cnn, losses


# %% [markdown]
# ## Train both CNNs
#
# We train one CNN through each estimator for 20 epochs. The L-BFGS run takes most
# of the time, because every update solves the nonlinear fit and then the linear
# system of the backward pass. We use small images and a shallow CNN to keep this
# short on a CPU.

# %%
lbfgs_cnn, lbfgs_losses = train(lbfgs_parameters, epochs=20)

# %%
dictionary_cnn, dictionary_losses = train(dictionary_match, epochs=20)

# %% [markdown]
# ## Plot the training loss
#
# Each point is the mean parameter loss over one training epoch. Fresh noise makes
# individual epochs fluctuate, in the same way for both runs. The decrease over the
# full run shows that the gradients passing through each estimator are useful to the CNN.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show loss plotting code"}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout='constrained')
for axis, losses, title in zip(
    axes, (lbfgs_losses, dictionary_losses), ('CNN + L-BFGS', 'CNN + dictionary'), strict=True
):
    axis.semilogy(range(1, len(losses) + 1), losses, '.-')
    axis.set(xlabel='Epoch', ylabel='Normalized parameter error', title=title)
plt.show()

# %% [markdown]
# ## Compare validation examples
#
# We now fit the same noisy validation images with and without the CNN correction.
# The difference between the two rows of each estimator shows what its CNN has
# learned. `~mr2.operators.functionals.L1Norm` with averaging gives the mean absolute
# error of the maps.
#
# ```{note}
# The two estimators solve different fitting problems: L-BFGS includes bounds and a
# regularizer, whereas dictionary matching uses a discrete search and one refinement
# step. Compare each estimator with and without its CNN, not the two with each other.
# ```

# %%
validation_t2_maps = {}
print(f'{"":<18}{"M0 MAE (a.u.)":>15}{"T2 MAE (ms)":>14}')
for name, cnn, estimate in (
    ('L-BFGS', lbfgs_cnn, lbfgs_parameters),
    ('Dictionary', dictionary_cnn, dictionary_match),
):
    # Disable the CNN graph; L-BFGS still needs autograd inside its forward fit.
    with torch.no_grad():
        corrected = validation_data + cnn(validation_data.movedim(0, 1)).movedim(1, 0)
    for label, echoes in ((name, validation_data), (f'CNN + {name}', corrected)):
        m0, t2 = (value.detach() for value in estimate(echoes))
        (m0_error,) = mr2.operators.functionals.L1Norm(validation_m0, divide_by_n=True)(m0)
        (t2_error,) = mr2.operators.functionals.L1Norm(validation_t2, divide_by_n=True)(t2)
        print(f'{label:<18}{m0_error.item():>15.4f}{1000 * t2_error.item():>14.2f}')
    validation_t2_maps[name] = t2

# %% [markdown]
# We show three validation phantoms with different tissue values. All $T_2$ maps use the
# same color scale. The last two columns show the error of each estimator after the
# CNN correction.

# %% tags=["hide-input"] mystnb={"code_prompt_show": "Show validation plotting code"}
fig, axes = plt.subplots(3, 5, figsize=(13, 8), layout='constrained')
for row, index in enumerate((0, 3, 6)):
    maps = (
        validation_t2[index],
        validation_t2_maps['L-BFGS'][index],
        validation_t2_maps['Dictionary'][index],
        validation_t2_maps['L-BFGS'][index] - validation_t2[index],
        validation_t2_maps['Dictionary'][index] - validation_t2[index],
    )
    for column, (axis, image) in enumerate(zip(axes[row], maps, strict=True)):
        if column < 3:
            t2_image = axis.imshow(1000 * image, vmin=35, vmax=180, cmap=Colormap('navia').to_mpl())
        else:
            error_image = axis.imshow(1000 * image, vmin=-30, vmax=30, cmap='RdBu_r')
        axis.set_axis_off()
for axis, title in zip(
    axes[0], ('Target $T_2$', 'CNN + L-BFGS', 'CNN + dictionary', 'L-BFGS error', 'Dictionary error'), strict=True
):
    axis.set_title(title)
fig.colorbar(t2_image, ax=list(axes[:, :3].flatten()), label='$T_2$ (ms)', shrink=0.6)
fig.colorbar(error_image, ax=list(axes[:, 3:].flatten()), label='Error (ms)', shrink=0.6)
plt.show()

# %% [markdown]
# ## Next steps
#
# Here the estimators fit echo images directly. As a next step, add an acquisition
# model in front of the signal model so that the fit starts from k-space data, as in
# <project:qmri_t1_mapping_with_grad_acq.ipynb>. You can also reduce ``max_iterations``
# of the L-BFGS fit and see how an inaccurate forward solve affects training, or
# change the regularization weight $\alpha$, which is an input of the operator and
# could itself be learned. <project:qmri_cardiac_fingerprinting.ipynb> uses dictionary
# matching on measured data.
