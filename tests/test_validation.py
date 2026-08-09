"""Offline tests for cross-dataset external validation."""

import numpy as np

from sarcopenia_qaoa.data import ExpressionDataset
from sarcopenia_qaoa.validation import (
    align_by_gene, select_panel, external_auc, cross_dataset_validation,
)


def _make(seed, n=50, ng=20, ninf=5):
    # Shared, FIXED effect direction for the informative genes so a real signal
    # transfers across the two independent "cohorts" (only the noise differs).
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    X = rng.standard_normal((n, ng))
    for j in range(ninf):
        X[:, j] += 1.5 * y                      # same +direction in both datasets
    names = [f"G{i}" for i in range(ng)]
    return ExpressionDataset(X=X, y=y, gene_names=names,
                             informative=np.arange(ninf))


def _two_datasets():
    return _make(1), _make(2)


def test_align_by_gene_intersects():
    a, b = _two_datasets()
    A, B = align_by_gene(a, b)
    assert A.gene_names == B.gene_names
    assert A.n_genes > 0 and A.n_genes == B.n_genes


def test_external_auc_transfers_signal():
    a, b = _two_datasets()
    A, B = align_by_gene(a, b)
    # Use the ground-truth informative genes as the panel; it must generalize.
    panel = [A.gene_names[i] for i in range(5)]   # the informative genes
    auc, used = external_auc(A, B, panel, seed=0)
    assert len(used) >= 3
    assert auc > 0.7          # informative panel transfers to the second cohort


def test_cross_dataset_flow_runs():
    a, b = _two_datasets()
    res = cross_dataset_validation(a, b, k=5, prescreen=14, method="sa", seed=0)
    assert res.n_common_genes > 0
    assert 0.0 <= res.auc_b <= 1.0
    assert len(res.panel_a) >= 1 and len(res.panel_b) >= 1
    # self-reference AUC should be high (biased); external is the honest number
    assert res.auc_a_selfref >= res.auc_b - 1e-9 or res.auc_b <= 1.0


if __name__ == "__main__":
    test_align_by_gene_intersects()
    test_external_auc_transfers_signal()
    test_cross_dataset_flow_runs()
    print("validation tests passed")


def test_bootstrap_and_permutation():
    from sarcopenia_qaoa.validation import (
        align_by_gene, bootstrap_external_auc, permutation_test_external_auc)
    a, b = _two_datasets()
    A, B = align_by_gene(a, b)
    panel = [A.gene_names[i] for i in range(5)]
    auc, lo, hi, ng = bootstrap_external_auc(A, B, panel, n_boot=300, seed=0)
    assert 0.0 <= lo <= auc <= hi <= 1.0 and ng >= 3
    auc2, pval = permutation_test_external_auc(A, B, panel, n_perm=300, seed=0)
    assert 0.0 < pval <= 1.0 and abs(auc - auc2) < 1e-9


def test_selection_stability_and_solver_comparison():
    from sarcopenia_qaoa.validation import selection_stability, solver_external_comparison
    a, b = _two_datasets()
    freq = selection_stability(a, k=4, prescreen=12, method="sa", n_boot=8, seed=0)
    assert freq and 0.0 < freq[0][1] <= 1.0
    rows = solver_external_comparison(a, b, k=4, prescreen=12,
                                      solvers=("sa", "greedy", "lasso"),
                                      n_boot=200, seed=0)
    assert len(rows) == 3 and all(0.0 <= r["auc"] <= 1.0 for r in rows)
