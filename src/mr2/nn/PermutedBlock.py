"""Block that applies a submodule along selected spatial dimensions."""

from collections.abc import Sequence
from math import prod

import torch
from torch import nn

from mr2.nn.CondMixin import CondMixin, call_with_cond
from mr2.utils.reshape import normalize_index, normalize_indices


class PermutedBlock(CondMixin, nn.Module):
    """Apply a submodule along selected spatial dimensions."""

    apply_along_dim: tuple[int, ...]
    module: nn.Module

    def __init__(self, apply_along_dim: Sequence[int], module: nn.Module, features_dim: int = 1):
        """Initialize the PermutedBlock.

        All dimensions that are neither the feature dimension nor in `apply_along_dim` are moved to the batch.
        Use ``features_dim=-4`` for images with shape ``(... coils z y x)``. For example,
        ``PermutedBlock((-2, -1), net, features_dim=-4)`` applies a 2D network to all slices, and
        ``PermutedBlock((1, -2, -1), net, features_dim=-4)`` applies a 3D network along the second, y, and x dimension.

        Parameters
        ----------
        apply_along_dim
            Spatial dimension indices to use when applying the module.
            These will be moved to the last dimensions.
        module
            Module to apply on the selected dims.
        features_dim
            Index of the features dimension. If it is the last dimension, it stays the last dimension, as common in
            transformer models. Otherwise, it is moved to the second dimension.
        """
        super().__init__()
        self.apply_along_dim = tuple(apply_along_dim)
        self.module = module
        self.features_dim = features_dim

    def __call__(self, x: torch.Tensor, *, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the module along the selected dimensions.

        Parameters
        ----------
        x
            Input tensor
        cond
            Conditioning tensor, passed to the module if it supports conditioning
            (that is, if it is a subclass of `~mr2.nn.CondMixin`)

        Returns
        -------
            Output tensor.
        """
        return super().__call__(x, cond=cond)

    def forward(self, x: torch.Tensor, *, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the module along the selected dimensions."""
        keep = sorted(normalize_indices(x.ndim, self.apply_along_dim))
        features = normalize_index(x.ndim, self.features_dim)
        if features in keep:
            raise ValueError('Features dimension should not be in apply_along_dim.')
        batch = [d for d in range(x.ndim) if d not in (*keep, features)]
        if 0 in keep or not batch:
            raise ValueError('A batch dimension is required and should not be in apply_along_dim.')
        permute = (*batch, *keep, features) if features == x.ndim - 1 else (*batch, features, *keep)
        h = x.permute(permute)
        batch_shape = h.shape[: len(batch)]
        h = h.flatten(0, len(batch) - 1)
        if cond is not None and isinstance(self.module, CondMixin) and cond.shape[0] not in (1, h.shape[0]):
            cond = cond.repeat_interleave(prod(batch_shape[1:]), dim=0)
        h = call_with_cond(self.module, h, cond=cond).unflatten(0, batch_shape)
        return h.permute([permute.index(d) for d in range(x.ndim)])
