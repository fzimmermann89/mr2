"""Run with python benchmarks/cg.py [cpu|cuda] to compare stopping modes and CUDA graph replay."""

import sys

import torch
from torch.utils.benchmark import Timer

from mr2.algorithms.optimizers import cg


def benchmark(device: str, shape: tuple[int, int]) -> None:
    """Time ten iterations of a 14-coil SENSE solve with resident inputs."""
    torch.manual_seed(42)
    rhs = torch.randn(shape, dtype=torch.complex64).to(device)
    coils = torch.randn(14, *shape, dtype=torch.complex64).to(device)
    coils = coils / coils.norm(dim=0)
    mask = torch.arange(shape[0], device=device)[:, None] % 3 == 0

    def normal(x: torch.Tensor) -> tuple[torch.Tensor]:
        k = torch.fft.fftn(coils * x, dim=(-2, -1), norm='ortho')
        images = torch.fft.ifftn(mask * k, dim=(-2, -1), norm='ortho')
        return ((coils.conj() * images).sum(0) + 0.01 * x,)

    def solve(tolerance: float | None) -> torch.Tensor:
        return cg(normal, rhs, tolerance=tolerance, max_iterations=10)[0]

    reference = solve(0)
    torch.testing.assert_close(solve(None), reference)
    cases = ['solve(0)', 'solve(None)']
    if device == 'cuda':
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                solve(None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = solve(None)
        graph.replay()
        torch.testing.assert_close(result, reference)
        cases.append('graph.replay()')
    for statement in cases:
        timer = Timer(statement, globals=locals())
        print(device, shape, statement, round(timer.blocked_autorange(min_run_time=1).median * 1000, 3), 'ms')  # noqa: T201


if __name__ == '__main__':
    torch.set_num_threads(1)
    benchmark(sys.argv[1], (176, 232))
    benchmark(sys.argv[1], (384, 384))
