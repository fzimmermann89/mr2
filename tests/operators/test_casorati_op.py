"""Tests for the Casorati matrix operator."""

import torch
from mr2.operators import CasoratiOp
from mr2.utils import RandomGenerator

from tests import dotproduct_adjointness_test


def test_casorati_op() -> None:
    """Combine nonadjacent dimensions in the requested order and preserve batch axes."""
    rng = RandomGenerator(seed=0)
    x = rng.complex64_tensor((2, 3, 4, 5))
    op = CasoratiOp(dim=1, domain_size=(5, 2), joint_dims=(-1, 0))
    expected = x.permute(2, 3, 0, 1).reshape(4, 10, 3)
    torch.testing.assert_close(op(x)[0], expected)
    dotproduct_adjointness_test(op, x, rng.complex64_tensor(expected.shape))
