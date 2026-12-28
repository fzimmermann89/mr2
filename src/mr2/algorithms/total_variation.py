"""Terms of a total variation (TV) penalty."""

from collections.abc import Sequence

import torch

from mr2.operators.FiniteDifferenceOp import FiniteDifferenceOp
from mr2.operators.functionals import L21Norm
from mr2.operators.LinearOperatorMatrix import LinearOperatorMatrix
from mr2.operators.ProximableFunctionalSeparableSum import ProximableFunctionalSeparableSum
from mr2.utils.reshape import normalize_indices


def total_variation(
    ndim: int, regularization_dim: Sequence[int | Sequence[int]], regularization_weight: torch.Tensor
) -> tuple[ProximableFunctionalSeparableSum, LinearOperatorMatrix]:
    r"""Create the functionals and operators of a total variation penalty.

    The penalty is :math:`\sum_i l_i \sum_r \sqrt{\sum_{d \in D_i} |\nabla_d x|_r^2}` with the finite differences
    :math:`\nabla_d` along dimension :math:`d` and the voxels :math:`r`.

    Parameters
    ----------
    ndim
        Number of dimensions of the image :math:`x`.
    regularization_dim
        Dimensions :math:`D_i` of each term. A term with more than one dimension is isotropic.
    regularization_weight
        Strength :math:`l_i` of each term.

    Returns
    -------
        Norms of the terms and the finite difference operators as rows of a matrix with a single column.

    Raises
    ------
    ValueError
        If a dimension is repeated or if the number of weights and terms do not match.
    """
    if len(regularization_dim) != len(regularization_weight):
        raise ValueError('Regularization dimensions and weights must have the same length')
    dims = [normalize_indices(ndim, dim, unique=False) for dim in regularization_dim]
    if sum(map(len, dims)) != len(set().union(*dims)):
        raise ValueError('Repeated values are not allowed in regularization_dim')
    norms = ProximableFunctionalSeparableSum(*(L21Norm(weight=weight, group_dim=0) for weight in regularization_weight))
    return norms, LinearOperatorMatrix([[FiniteDifferenceOp(dim, mode='forward')] for dim in dims])
