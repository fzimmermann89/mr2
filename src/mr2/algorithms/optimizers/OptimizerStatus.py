"""Optimizer Status base class."""

from dataclasses import dataclass

import torch


@dataclass
class OptimizerStatus:
    """Base class for OptimizerStatus."""

    solution: tuple[torch.Tensor, ...]
    """Current estimate(s) of the solution. """

    iteration_number: int
    """Current iteration of the (iterative) algorithm."""
