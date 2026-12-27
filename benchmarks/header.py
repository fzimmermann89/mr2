"""Run python benchmarks/header.py cpu or cuda on each revision to compare index construction."""

import sys
from dataclasses import fields

import torch
from torch.utils.benchmark import Timer

from mr2.data.AcqInfo import AcqIdx
from mr2.data.IHeader import ImageIdx


def benchmark(device: str) -> None:
    """Construct acquisition and image indices for 16 slices with 176 lines each."""
    slices = torch.arange(16, device=device).view(-1, 1, 1, 1, 1).expand(-1, 1, 1, 176, 1).contiguous()
    indices = {f.name: torch.zeros_like(slices) for f in fields(AcqIdx) if f.init}
    indices['slice'] = slices
    timer = Timer(
        'ImageIdx.from_acqidx(AcqIdx(**indices))', globals={'AcqIdx': AcqIdx, 'ImageIdx': ImageIdx, 'indices': indices}
    )
    print(timer.blocked_autorange(min_run_time=1))  # noqa: T201


if __name__ == '__main__':
    benchmark(sys.argv[1])
