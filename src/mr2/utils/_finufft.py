"""Internal FINUFFT tolerance selection."""

import re
from collections.abc import Sequence
from importlib.metadata import version
from math import hypot

import torch

_version_match = re.match(r'^(\d+)\.(\d+)', version('finufft'))
_FINUFFT_HAS_TOL_CHECK = _version_match is not None and tuple(map(int, _version_match.groups())) >= (2, 6)


def _finufft_eps(tensor: torch.Tensor, shape: Sequence[int], oversampling: float = 0.0) -> float:
    """Select an achievable tolerance for the CPU grid and spreading kernel."""
    if tensor.is_cuda or not _FINUFFT_HAS_TOL_CHECK:
        return 1e-6
    # FINUFFT 2.6 models the floor as 0.35 * machine epsilon * grid diagonal.
    # Leave headroom without unnecessarily widening the spreading kernel.
    eps = max(1e-6, 0.5 * torch.finfo(tensor.dtype).eps * hypot(*shape))
    # At factor 1.25, FINUFFT caps the float32 kernel width to avoid cancellation.
    if oversampling == 1.25 and tensor.dtype in (torch.float32, torch.complex64):
        eps = max(eps, 2e-5)
    return eps
