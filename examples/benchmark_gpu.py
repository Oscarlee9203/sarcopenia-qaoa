"""
Measure the real GPU speedup by comparing three optimizer/backends on the SAME
QUBO instance:

  1. CPU              — NumPy statevector, L-BFGS
  2. GPU (unbatched)  — CUDA-Q, COBYLA: one observe per step (launch-bound baseline)
  3. GPU (batched)    — CUDA-Q, L-BFGS on batched finite-difference gradients:
                        each step is a single batched observe of (1 + 4p) circuits

It prints wall-clock time and the achieved QUBO energy for each, plus two honest
speedup ratios:

  * launch-bound fix  =  GPU-unbatched time / GPU-batched time
  * GPU vs CPU        =  CPU time / GPU-batched time

Usage (on the DGX B200):
    python examples/benchmark_gpu.py --prescreen 20 --k 8 --p 3
    python examples/benchmark_gpu.py --prescreen 22 --k 8 --p 4 --no-cpu
"""

import argparse
import time

import numpy as np

from sarcopenia_qaoa import (
    make_synthetic_expression, preprocess, prescreen_features,
    relevance_vector, redundancy_matrix, build_mrmr_qubo, solve_qaoa,
)
from sarcopenia_qaoa import cudaq_available


def build_qubo(prescreen, k, seed):
    ds = make_synthetic_expression(seed=seed)
    ds = preprocess(ds)
    ds = prescreen_features(ds, n_keep=prescreen)
    rel = relevance_vector(ds.X, ds.y, seed=seed)
    red = redundancy_matrix(ds.X)
    return build_mrmr_qubo(rel, red, k=k, gamma=0.5, gwas_prior=ds.gwas_prior)


def timed(**kw):
    t0 = time.time()
    res = solve_qaoa(**kw)
    return time.time() - t0, res


def main():
    ap = argparse.ArgumentParser(description="GPU launch-bound benchmark")
    ap.add_argument("--prescreen", type=int, default=20, help="qubits")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--target", default="nvidia")
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU baseline (can be slow)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    qubo = build_qubo(args.prescreen, args.k, args.seed)
    common = dict(qubo=qubo, p=args.p, n_restarts=args.restarts,
                  maxiter=args.maxiter, seed=args.seed)
    print(f"Instance: {qubo.n} qubits, k={args.k}, p={args.p}, "
          f"restarts={args.restarts}, maxiter={args.maxiter}\n")

    rows = []

    if not args.no_cpu:
        if qubo.n > 22:
            print("(CPU baseline skipped: >22 qubits is impractical for the NumPy sim)\n")
        else:
            print("Running CPU (NumPy, L-BFGS) ...", flush=True)
            t, r = timed(backend="numpy", optimizer="lbfgs", **common)
            rows.append(("CPU (NumPy, L-BFGS)", t, r.energy))

    if cudaq_available():
        print("Running GPU unbatched (CUDA-Q, COBYLA) ...", flush=True)
        t, r = timed(backend="cudaq", optimizer="cobyla", cudaq_target=args.target, **common)
        rows.append((f"GPU unbatched (COBYLA, {r.backend})", t, r.energy))

        print("Running GPU batched (CUDA-Q, L-BFGS) ...", flush=True)
        t, r = timed(backend="cudaq", optimizer="lbfgs", cudaq_target=args.target, **common)
        rows.append((f"GPU batched (L-BFGS, {r.backend})", t, r.energy))
    else:
        print("(cudaq not importable — GPU rows skipped; run this on the DGX B200)\n")

    print("\n=== Benchmark ===")
    print(f"{'config':<40}{'time (s)':>12}{'QUBO energy':>14}")
    print("-" * 66)
    for name, t, e in rows:
        print(f"{name:<40}{t:>12.2f}{e:>14.4f}")

    # Speedup ratios.
    by = {name: t for name, t, _ in rows}
    gpu_unb = next((t for n, t, _ in rows if n.startswith("GPU unbatched")), None)
    gpu_bat = next((t for n, t, _ in rows if n.startswith("GPU batched")), None)
    cpu = next((t for n, t, _ in rows if n.startswith("CPU")), None)
    print()
    if gpu_unb and gpu_bat:
        print(f"launch-bound fix (GPU unbatched / GPU batched): {gpu_unb / gpu_bat:.1f}x")
    if cpu and gpu_bat:
        print(f"GPU vs CPU (CPU / GPU batched):                 {cpu / gpu_bat:.1f}x")


if __name__ == "__main__":
    main()
