"""Peak achievable GFLOP/s for the roofline (E0).

Times large dense matrix multiplies through NumPy's BLAS (OpenBLAS on pip installs),
which gets close to the CPU's practical peak. Run with a fixed thread count:

    python bench/peak_flops.py --threads 16 --out results/e0_flops.csv

Thread count must be set before NumPy is imported, so it is read from the
command line first and exported to the BLAS environment variables.
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 4096])
parser.add_argument("--trials", type=int, default=5)
parser.add_argument("--out", default=None, help="append CSV rows here (else stdout)")
parser.add_argument("--label", default="", help="free-text tag, e.g. 'P-cores only'")
args = parser.parse_args()

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = str(args.threads)

import time  # noqa: E402

import numpy as np  # noqa: E402

HEADER = "dtype,threads,n,best_GFLOPs,median_GFLOPs,label\n"


def bench(n: int, dtype) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n)).astype(dtype)
    b = rng.standard_normal((n, n)).astype(dtype)
    c = a @ b  # warm-up
    flops = 2.0 * n**3
    results = []
    for _ in range(args.trials):
        t0 = time.perf_counter()
        c = a @ b
        dt = time.perf_counter() - t0
        results.append(flops / dt / 1e9)
    del c
    results.sort()
    return results[-1], results[len(results) // 2]


rows = []
for dtype in (np.float32, np.float64):
    for n in args.sizes:
        best, med = bench(n, dtype)
        name = np.dtype(dtype).name
        rows.append(f"{name},{args.threads},{n},{best:.2f},{med:.2f},{args.label}\n")
        print(f"{name:8s} threads={args.threads:2d} n={n:5d}  best={best:8.1f}  median={med:8.1f} GFLOP/s",
              file=sys.stderr)

if args.out:
    new_file = not os.path.exists(args.out)
    with open(args.out, "a") as f:
        if new_file:
            f.write(HEADER)
        f.writelines(rows)
else:
    sys.stdout.write(HEADER)
    sys.stdout.writelines(rows)
