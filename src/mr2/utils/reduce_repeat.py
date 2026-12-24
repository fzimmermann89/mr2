"""reduce_repeat utility function."""

from collections.abc import Sequence

import torch

from mr2.utils.reshape import normalize_indices


def reduce_repeat(tensor: torch.Tensor, tol: float = 1e-6, dim: Sequence[int] | None = None) -> torch.Tensor:
    """Replace dimensions with all equal values with singletons.

    Parameters
    ----------
    tensor
        Input tensor
    tol
        tolerance. Integer and boolean tensors are always compared exactly.
    dim
        dimensions to try to reduce to singletons. `None` means all.
    """
    if dim is not None:
        dim = normalize_indices(tensor.ndim, dim, unique=False)
    if tensor.numel() == 0:
        return tensor

    values = tensor.detach()  # the comparison does not need gradients
    if values.is_conj():
        values = values.conj()  # conjugation does not change the result
    if values.is_complex():
        values = torch.view_as_real(values)

    def is_constant(x: torch.Tensor, d: int) -> bool:
        if not x.is_floating_point():
            return bool((x == x.narrow(d, 0, 1)).all())
        low, high = x.aminmax(dim=d)
        return bool((high - low <= tol).all())

    def can_be_singleton(d: int) -> bool:
        if dim is not None and d not in dim:
            # not in the list of dimensions to reduce
            return False
        if tensor.stride(d) == 0 or tensor.shape[d] == 1:
            # broadcasted or singleton dimension
            return True
        # Checking a single line first avoids reading the full tensor for most non-constant dimensions.
        line = tuple(slice(None) if i == d else slice(n // 2, n // 2 + 1) for i, n in enumerate(tensor.shape))
        return is_constant(values[line], d) and is_constant(values, d)

    index = tuple(slice(0, 1) if can_be_singleton(d) else slice(None) for d in range(tensor.ndim))
    reduced = tensor[index]
    # A view keeps the memory of the full tensor alive, but a copy would allocate remaining broadcasted dimensions.
    broadcasted = any(stride == 0 and n > 1 for n, stride in zip(reduced.shape, reduced.stride(), strict=True))
    return reduced if broadcasted or reduced.shape == tensor.shape else reduced.clone()
