"""Run python benchmarks/fft.py cpu or cuda on each revision to compare centered transforms."""

import sys

import torch
from torch.utils.benchmark import Timer

from mr2.operators import FastFourierOp


def benchmark(device: str) -> None:
    """Time the default three-axis transform on a stack of 2D coil images."""
    op = FastFourierOp()
    for shape in [(14, 1, 176, 232), (14, 1, 256, 256)]:
        x = torch.randn(shape, dtype=torch.complex64, device=device)
        timer = Timer('op(x)', globals=locals(), label=str(shape))
        print(timer.blocked_autorange(min_run_time=1))  # noqa: T201


if __name__ == '__main__':
    benchmark(sys.argv[1])
