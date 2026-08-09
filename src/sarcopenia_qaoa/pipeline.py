"""
End-to-end pipeline (proposal section 5.1).

Stages:
  1. Data integration & preprocessing
  2. Feature pre-screening + relevance/redundancy matrices
  3. QUBO / PCBO construction (with GWAS-prior fusion)
  4. QAOA/RQAOA solve + classical baselines
  5. Evaluation / novelty scoring

Runs entirely on synthetic data by default so the whole thing executes on a
laptop. Point ``PipelineConfig.dataset_loader`` at a real GTEx/GEO loader to run
on actual expression data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .data import make_synthetic_expression, ExpressionDataset
from .preprocess import preprocess, prescreen_features
from .infotheory import relevance_vector, redundancy_matrix
from .qubo import build_mrmr_qubo
from .qaoa import solve_qaoa
from .rqaoa import solve_rqaoa
from .baselines import (
    solve_bruteforce,
    solve_simulated_annealing,
    solve_greedy_mrmr,
    solve_lasso,
)
from .evaluate import evaluate_panel, compare_solvers


@dataclass
class PipelineConfig:
    # data
    dataset_loader: Optional[Callable[[], ExpressionDataset]] = None
    n_samples: int = 300
    n_informative: int = 6
    n_redundant: int = 6
    n_noise: int = 88
    # pre-screen / QUBO
    n_prescreen: int = 14
    k: int = 6
    alpha: float = 1.0
    beta: float = 1.0
    lam: Optional[float] = None
    gamma: float = 0.5          # GWAS-prior weight
    redundancy_method: str = "correlation"
    # QAOA
    qaoa_p: int = 3
    qaoa_restarts: int = 12
    qaoa_backend: str = "auto"       # "auto" | "numpy" | "cudaq"
    cudaq_target: str = "nvidia"     # "nvidia" | "nvidia-mgpu" | "tensornet"
    use_rqaoa: bool = False
    rqaoa_cutoff: int = 14
    rqaoa_p: int = 2
    rqaoa_shots: int = 3000
    rqaoa_reopt_every: int = 2
    # misc
    seed: int = 0
    verbose: bool = True


@dataclass
class PipelineResult:
    scores: list
    qubo: object
    dataset: ExpressionDataset
    solutions: dict = field(default_factory=dict)

    def report(self) -> str:
        return compare_solvers(self.scores)


def _log(cfg, msg):
    if cfg.verbose:
        print(msg)


def run_pipeline(cfg: Optional[PipelineConfig] = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()

    # -- Stage 1: data + preprocessing -------------------------------------
    _log(cfg, "[1/5] Loading and preprocessing expression data ...")
    if cfg.dataset_loader is not None:
        ds = cfg.dataset_loader()
    else:
        ds = make_synthetic_expression(
            n_samples=cfg.n_samples,
            n_informative=cfg.n_informative,
            n_redundant=cfg.n_redundant,
            n_noise=cfg.n_noise,
            seed=cfg.seed,
        )
    ds = preprocess(ds, log_transform=False, standardize=True)

    # -- Stage 2: pre-screen + info-theory ---------------------------------
    _log(cfg, f"[2/5] Pre-screening {ds.n_genes} -> {cfg.n_prescreen} genes ...")
    ds = prescreen_features(ds, n_keep=cfg.n_prescreen, gwas_weight=cfg.gamma)
    rel = relevance_vector(ds.X, ds.y, seed=cfg.seed)
    red = redundancy_matrix(ds.X, method=cfg.redundancy_method)

    # -- Stage 3: QUBO construction ----------------------------------------
    _log(cfg, f"[3/5] Building mRMR QUBO (n={ds.n_genes}, k={cfg.k}) ...")
    qubo = build_mrmr_qubo(
        relevance=rel,
        redundancy=red,
        k=cfg.k,
        alpha=cfg.alpha,
        beta=cfg.beta,
        lam=cfg.lam,
        gamma=cfg.gamma,
        gwas_prior=ds.gwas_prior,
    )

    # -- Stage 4: solve (quantum + classical) ------------------------------
    _log(cfg, "[4/5] Solving with QAOA/RQAOA and classical baselines ...")
    solutions = {}

    if cfg.use_rqaoa:
        xq, _ = solve_rqaoa(
            qubo, n_cutoff=cfg.rqaoa_cutoff, p=cfg.rqaoa_p,
            backend=cfg.qaoa_backend, target=cfg.cudaq_target,
            shots=cfg.rqaoa_shots, reopt_every=cfg.rqaoa_reopt_every,
            seed=cfg.seed, verbose=cfg.verbose,
        )
        q_label = f"RQAOA(p={cfg.rqaoa_p})"
    else:
        qres = solve_qaoa(
            qubo, p=cfg.qaoa_p, n_restarts=cfg.qaoa_restarts, seed=cfg.seed,
            backend=cfg.qaoa_backend, cudaq_target=cfg.cudaq_target,
        )
        xq = qres.x
        q_label = f"QAOA(p={cfg.qaoa_p},{qres.backend})"
    solutions[q_label] = xq

    x_sa, _ = solve_simulated_annealing(qubo, seed=cfg.seed)
    solutions["SimAnneal"] = x_sa

    solutions["greedy-mRMR"] = solve_greedy_mrmr(rel, red, cfg.k)

    try:
        solutions["LASSO"] = solve_lasso(ds.X, ds.y, cfg.k, seed=cfg.seed)
    except Exception as e:  # sklearn missing
        _log(cfg, f"    (skipping LASSO: {e})")

    if ds.n_genes <= 20:
        x_ex, _ = solve_bruteforce(qubo)
        solutions["exact"] = x_ex

    # -- Stage 5: evaluate --------------------------------------------------
    _log(cfg, "[5/5] Evaluating panels ...")
    scores = [
        evaluate_panel(ds, qubo, x, solver=name, seed=cfg.seed)
        for name, x in solutions.items()
    ]
    # Sort by QUBO energy (primary quality metric).
    scores.sort(key=lambda s: s.qubo_energy)

    return PipelineResult(scores=scores, qubo=qubo, dataset=ds, solutions=solutions)


if __name__ == "__main__":  # pragma: no cover
    result = run_pipeline()
    print("\n=== Solver comparison (sorted by QUBO energy) ===")
    print(result.report())
