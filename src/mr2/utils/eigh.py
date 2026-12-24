"""Eigendecomposition of Hermitian matrices."""

import torch


def eigh(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate the eigenvalues and eigenvectors of (batched) Hermitian matrices.

    Same as `torch.linalg.eigh`, but correct for all versions of CUDA: In PyTorch builds using CUDA 12.6, the result for
    batches of complex matrices can silently be wrong [ISSUE]_. These are calculated on the CPU.

    Parameters
    ----------
    matrix
        Hermitian matrices with shape `(... n n)`

    Returns
    -------
        eigenvalues in ascending order with shape `(... n)` and eigenvectors as columns with shape `(... n n)`

    References
    ----------
    .. [ISSUE] https://github.com/pytorch/pytorch/issues/192483
    """
    if str(torch.version.cuda).startswith('12.6') and matrix.is_cuda and matrix.is_complex() and matrix.ndim > 2:
        values, vectors = torch.linalg.eigh(matrix.cpu())
        return values.to(matrix.device), vectors.to(matrix.device)
    values, vectors = torch.linalg.eigh(matrix)
    return values, vectors
