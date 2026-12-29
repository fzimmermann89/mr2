"""Total Variation (TV) Denoising using PDHG."""

from __future__ import annotations

from collections.abc import Sequence
from typing import overload

import torch

from mr2.algorithms.optimizers.pdhg import pdhg
from mr2.algorithms.total_variation import total_variation
from mr2.data.IData import IData
from mr2.operators.functionals import L2NormSquared
from mr2.operators.IdentityOp import IdentityOp


@overload
def total_variation_denoising(
    idata: IData,
    regularization_dim: Sequence[int | Sequence[int]],
    regularization_weight: float | Sequence[float] | Sequence[torch.Tensor],
    initial_image: torch.Tensor | None = None,
    max_iterations: int = 100,
    tolerance: float = 0,
) -> IData: ...


@overload
def total_variation_denoising(
    idata: torch.Tensor,
    regularization_dim: Sequence[int | Sequence[int]],
    regularization_weight: float | Sequence[float] | Sequence[torch.Tensor],
    initial_image: torch.Tensor | None = None,
    max_iterations: int = 100,
    tolerance: float = 0,
) -> torch.Tensor: ...


def total_variation_denoising(
    idata: IData | torch.Tensor,
    regularization_dim: Sequence[int | Sequence[int]],
    regularization_weight: float | Sequence[float] | Sequence[torch.Tensor],
    initial_image: torch.Tensor | None = None,
    max_iterations: int = 100,
    tolerance: float = 0,
) -> IData | torch.Tensor:
    r"""Apply total variation denoising.

    This algorithm solves the problem :math:`\min_x ||x - y||_2^2 + \sum_i l_i ||\nabla_i x||_{2,1}`
    by using the PDHG-algorithm. :math:`y` is the given noisy image, :math:`l_i` are the strengths of the regularization
    terms and :math:`\nabla_i` is the finite difference operator applied to :math:`x` along the dimensions of term
    :math:`i`. The norm :math:`||\cdot||_{2,1}` is the sum over all voxels of the magnitude of the complex
    gradient vector. A term with several dimensions is isotropic: it does not favor edges along the axes.

    Parameters
    ----------
    idata
        input image
    regularization_dim
        Dimensions along which the total variation regularization is applied. Each entry is one term :math:`i`:
        a single dimension, or a sequence of dimensions with isotropic regularization.
        For example, ``[(-2, -1)]`` is isotropic in-plane, ``[-2, -1]`` is anisotropic, and ``[(-2, -1), 0]``
        regularizes dimension 0 separately from the isotropic in-plane term.
    regularization_weight
        Strengths of the regularization (:math:`l_i`). If a single value is given, it is applied to all terms.
        If a sequence is given, it must have the same length as `regularization_dim`.
    initial_image
        Initial image, moved to the input image device. If `None` then the target image :math:`y` will be used.
    max_iterations
        Maximum number of PDHG iterations.
    tolerance
        Tolerance of PDHG for relative change of the primal solution; if zero, `max_iterations` of PDHG are run.

    Returns
    -------
        the denoised image.
    """
    img_tensor = idata if isinstance(idata, torch.Tensor) else idata.data
    regularization_weight_ = torch.as_tensor(
        regularization_weight
        if isinstance(regularization_weight, Sequence)
        else [regularization_weight] * len(regularization_dim),
        device=img_tensor.device,
    )

    norms, nabla = total_variation(img_tensor.ndim, regularization_dim, regularization_weight_)
    initial_image = initial_image.to(img_tensor.device) if initial_image is not None else img_tensor

    (img_tensor,) = pdhg(
        f=L2NormSquared(target=img_tensor) | norms,
        g=None,
        operator=IdentityOp() % nabla,
        initial_values=(initial_image,),
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    return img_tensor if isinstance(idata, torch.Tensor) else IData(img_tensor, idata.header)
