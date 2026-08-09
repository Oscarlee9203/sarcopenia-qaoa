"""
sarcopenia_qaoa
===============

Reference implementation of the QAOA-based sarcopenia gene-discovery pipeline
described in the project proposal *"Sarcopenia Gene Discovery via QAOA on
DGX B200"* (Oscar, v1.0, July 2026).

The package formulates gene-subset selection as an mRMR-style QUBO
(max-relevance / min-redundancy + cardinality soft-constraint), converts it to
an Ising Hamiltonian, and solves it with QAOA. It is designed to run *anywhere*:

* By default it uses a small, dependency-light **NumPy statevector QAOA**
  simulator, so the whole pipeline runs on a laptop CPU.
* Optional GPU / accelerated backends (CUDA-Q + cuQuantum) are auto-detected
  when available, matching the DGX B200 stack in the proposal.

Classical baselines from the proposal (exact brute force, simulated annealing,
greedy mRMR, LASSO) are included for the quantum-vs-classical comparison.

This is a methodological scaffold that runs end-to-end on *synthetic* skeletal-
muscle expression data. Swapping in real GTEx / GEO / UK Biobank data only
requires replacing the loader in ``data.py`` (see the README).
"""

from .data import make_synthetic_expression, ExpressionDataset
from .preprocess import preprocess, prescreen_features
from .infotheory import relevance_vector, redundancy_matrix
from .qubo import QUBO, build_mrmr_qubo
from .qaoa import solve_qaoa, QAOAResult
from .qaoa_cudaq import solve_qaoa_cudaq, cudaq_available
from .rqaoa import solve_rqaoa
from .baselines import solve_bruteforce, solve_simulated_annealing, solve_greedy_mrmr, solve_lasso
from .evaluate import evaluate_panel, compare_solvers
from .pipeline import run_pipeline, PipelineConfig

__version__ = "1.0.0"

__all__ = [
    "make_synthetic_expression",
    "ExpressionDataset",
    "preprocess",
    "prescreen_features",
    "relevance_vector",
    "redundancy_matrix",
    "QUBO",
    "build_mrmr_qubo",
    "solve_qaoa",
    "QAOAResult",
    "solve_qaoa_cudaq",
    "cudaq_available",
    "solve_rqaoa",
    "solve_bruteforce",
    "solve_simulated_annealing",
    "solve_greedy_mrmr",
    "solve_lasso",
    "evaluate_panel",
    "compare_solvers",
    "run_pipeline",
    "PipelineConfig",
    "__version__",
]
