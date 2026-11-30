"""Compare dense split, dense complex and CSR applications of the reduced Z matrix."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from powerflow_torch_environment import load_case
from powerflow_torch_environment.backend import ComplexLinear

from .throughput import _sync


def _median_ms(run, synchronize, iterations):
    for _ in range(5):
        run()
    samples = []
    for _ in range(5):
        synchronize()
        start = perf_counter()
        for _ in range(iterations):
            run()
        synchronize()
        samples.append(1000 * (perf_counter() - start) / iterations)
    return median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    dtype = torch.float64
    for size in (5, 13, 34, 123):
        path = args.reference_root / f"opendss_environment/examples/case{size}"
        net = load_case(path).network
        load = np.setdiff1d(np.arange(len(net.nodes)), net.slack_indices)
        base = net.base_volts[load]
        y = net.admittance[np.ix_(load, load)] * base[:, None] * base / (1000 * net.base_kva)
        z = np.linalg.solve(y, np.eye(len(load)))
        split = ComplexLinear(z, device=device, dtype=dtype, representation="split")
        native = ComplexLinear(z, device=device, dtype=dtype, representation="complex")
        # The transpose applies CSR to column batches rather than row vectors.
        csr = split.matrix.T.contiguous().to_sparse_csr()
        generator = torch.Generator().manual_seed(42)
        for batch in (1, 64, 1024):
            inputs = torch.randn((batch, len(load), 2), dtype=dtype, generator=generator).to(device)

            def sparse():
                return torch.sparse.mm(csr, inputs.flatten(1).T).T.reshape_as(inputs)

            torch.testing.assert_close(native(inputs), split(inputs), rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(sparse(), split(inputs), rtol=1e-11, atol=1e-11)
            result = {key: _median_ms(run, lambda: _sync(device), args.iterations) for key, run in (
                ("split_ms", lambda: split(inputs)), ("complex_ms", lambda: native(inputs)), ("csr_ms", sparse)
            )}
            result.update(batch=batch, y_density=float(np.count_nonzero(y) / y.size),
                          z_density=float(np.count_nonzero(z) / z.size))
            print(f"case{size}", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
