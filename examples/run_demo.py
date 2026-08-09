"""
Demo: run the full QAOA sarcopenia gene-selection pipeline on synthetic data
and print a quantum-vs-classical comparison.

Usage:
    python examples/run_demo.py
    python examples/run_demo.py --prescreen 16 --k 6 --p 3 --rqaoa
"""

import argparse

from sarcopenia_qaoa import run_pipeline, PipelineConfig


def main():
    ap = argparse.ArgumentParser(description="Sarcopenia QAOA demo")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--prescreen", type=int, default=14, help="genes kept after pre-screen (= qubits)")
    ap.add_argument("--k", type=int, default=6, help="target panel size")
    ap.add_argument("--p", type=int, default=3, help="QAOA layers")
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--gamma", type=float, default=0.5, help="GWAS-prior weight")
    ap.add_argument("--backend", default="auto", choices=["auto", "numpy", "cudaq"],
                    help="QAOA backend; 'cudaq' runs on GPU (DGX B200)")
    ap.add_argument("--target", default="nvidia",
                    help="CUDA-Q target: nvidia | nvidia-mgpu | tensornet")
    ap.add_argument("--rqaoa", action="store_true", help="use recursive QAOA (warm-started)")
    ap.add_argument("--rqaoa-cutoff", type=int, default=14, help="residual size solved exactly")
    ap.add_argument("--rqaoa-p", type=int, default=2, help="QAOA layers inside RQAOA")
    ap.add_argument("--rqaoa-shots", type=int, default=3000, help="samples per correlation estimate")
    ap.add_argument("--rqaoa-reopt-every", type=int, default=2, help="re-optimize angles every N rounds")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = PipelineConfig(
        n_samples=args.samples,
        n_prescreen=args.prescreen,
        k=args.k,
        qaoa_p=args.p,
        qaoa_restarts=args.restarts,
        gamma=args.gamma,
        qaoa_backend=args.backend,
        cudaq_target=args.target,
        use_rqaoa=args.rqaoa,
        rqaoa_cutoff=args.rqaoa_cutoff,
        rqaoa_p=args.rqaoa_p,
        rqaoa_shots=args.rqaoa_shots,
        rqaoa_reopt_every=args.rqaoa_reopt_every,
        seed=args.seed,
    )
    result = run_pipeline(cfg)

    print("\n=== Solver comparison (sorted by QUBO energy; lower is better) ===")
    print(result.report())

    best = result.scores[0]
    print(f"\nBest panel ({best.solver}): {', '.join(best.genes)}")
    print(
        "Legend: 'info' = ground-truth informative genes recovered, "
        "'redun' = redundant duplicates (lower is better)."
    )


if __name__ == "__main__":
    main()
