"""
Cross-dataset external validation (proposal section 5.6).

A panel that both discriminates *and* has few literature co-mentions on one
dataset is only a hypothesis — the AUC on the dataset it was selected on is
optimistically biased (selection and evaluation on the same samples). This
module tests whether a panel generalizes to an INDEPENDENT cohort:

  1. select a panel on dataset A,
  2. train a simple classifier on A using that panel,
  3. measure its AUC on dataset B (never seen during selection),
  4. also select on B and report the gene overlap (selection stability).

Datasets from different platforms are aligned on shared gene symbols first. Note
the batch caveat: expression is standardized within each dataset independently,
which is a naive (but honest) batch control; formal batch correction is a later
refinement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .data import ExpressionDataset
from .preprocess import preprocess, prescreen_features
from .infotheory import relevance_vector, redundancy_matrix
from .qubo import build_mrmr_qubo
from .baselines import (
    solve_simulated_annealing, solve_greedy_mrmr, solve_lasso, solve_bruteforce,
)
from .rqaoa import solve_rqaoa


def _impute_cols(X: np.ndarray) -> np.ndarray:
    """Column-mean impute NaN so selection/classifier solvers never see NaN."""
    X = np.asarray(X, dtype=float)
    if not np.isnan(X).any():
        return X
    with np.errstate(invalid="ignore"):
        col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    idx = np.where(np.isnan(X))
    X = X.copy()
    X[idx] = np.take(col_mean, idx[1])
    return X


def align_by_gene(ds_a: ExpressionDataset, ds_b: ExpressionDataset):
    """Restrict two datasets to their shared gene symbols (same column order)."""
    set_b = set(ds_b.gene_names)
    common = [g for g in ds_a.gene_names if g in set_b]
    if not common:
        raise ValueError("No shared genes between the two datasets.")
    ia = {g: i for i, g in enumerate(ds_a.gene_names)}
    ib = {g: i for i, g in enumerate(ds_b.gene_names)}
    A = ExpressionDataset(X=_impute_cols(ds_a.X[:, [ia[g] for g in common]]), y=ds_a.y.copy(),
                          gene_names=list(common))
    B = ExpressionDataset(X=_impute_cols(ds_b.X[:, [ib[g] for g in common]]), y=ds_b.y.copy(),
                          gene_names=list(common))
    return A, B


def select_panel(ds: ExpressionDataset, k: int = 8, prescreen: int = 24,
                 method: str = "sa", backend: str = "numpy", seed: int = 0,
                 alpha: float = 1.0, beta: float = 1.0) -> List[str]:
    """Run preprocess -> prescreen -> QUBO -> solver and return selected genes.

    method: "rqaoa" | "sa" | "greedy" | "lasso" | "exact".
    alpha, beta: relevance / redundancy weights in the mRMR QUBO (exposed so a
    robustness sweep can vary the objective, not just the seed).
    """
    ds = preprocess(ds)
    ds = prescreen_features(ds, n_keep=prescreen)
    rel = relevance_vector(ds.X, ds.y, seed=seed)
    red = redundancy_matrix(ds.X)
    if method == "greedy":
        x = solve_greedy_mrmr(rel, red, k)
    elif method == "lasso":
        x = solve_lasso(ds.X, ds.y, k, seed=seed)
    else:
        qubo = build_mrmr_qubo(rel, red, k=k, alpha=alpha, beta=beta)
        if method == "rqaoa":
            x, _ = solve_rqaoa(qubo, backend=backend, seed=seed)
        elif method == "exact":
            x, _ = solve_bruteforce(qubo)
        else:
            x, _ = solve_simulated_annealing(qubo, seed=seed)
    return [ds.gene_names[i] for i in np.where(np.asarray(x) == 1)[0]]


def _zscore(X: np.ndarray) -> np.ndarray:
    """Column-wise z-score that tolerates NaN (microarray missing values).

    Mean/SD are computed ignoring NaN; any remaining NaN cell is set to 0,
    i.e. imputed to the column mean in z-scored space. This keeps every
    solver's panel usable even when a selected gene has sporadic missing
    probes, instead of crashing the downstream classifier.
    """
    X = np.asarray(X, dtype=float)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    Z = (X - mu) / sd
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


def external_auc(ds_train: ExpressionDataset, ds_test: ExpressionDataset,
                 panel_genes, seed: int = 0):
    """Train on ds_train's panel, evaluate AUC on ds_test. Returns (auc, genes_used)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    gt = {g: i for i, g in enumerate(ds_train.gene_names)}
    ge = {g: i for i, g in enumerate(ds_test.gene_names)}
    genes = [g for g in panel_genes if g in gt and g in ge]
    if not genes:
        raise ValueError("None of the panel genes are present in both datasets.")
    Xtr = _zscore(ds_train.X[:, [gt[g] for g in genes]])
    Xte = _zscore(ds_test.X[:, [ge[g] for g in genes]])
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(Xtr, ds_train.y)
    prob = clf.predict_proba(Xte)[:, 1]
    try:
        auc = float(roc_auc_score(ds_test.y, prob))
    except ValueError:
        auc = float("nan")
    return auc, genes


@dataclass
class ValidationResult:
    panel_a: List[str]
    panel_b: List[str]
    auc_b: float                 # A-selected panel evaluated on B
    auc_a_selfref: float         # A-selected panel evaluated on A (biased ref)
    overlap: List[str]
    n_common_genes: int
    def report(self) -> str:
        lines = [
            f"Common genes across datasets: {self.n_common_genes}",
            f"Panel selected on A ({len(self.panel_a)}): {', '.join(self.panel_a)}",
            f"Panel selected on B ({len(self.panel_b)}): {', '.join(self.panel_b)}",
            f"Overlap ({len(self.overlap)}): {', '.join(self.overlap) or 'none'}",
            "",
            f"AUC of A-panel on A (biased self-reference): {self.auc_a_selfref:.3f}",
            f"AUC of A-panel on B (external validation):   {self.auc_b:.3f}",
        ]
        return "\n".join(lines)


def cross_dataset_validation(
    ds_a: ExpressionDataset, ds_b: ExpressionDataset,
    k: int = 8, prescreen: int = 24, method: str = "sa",
    backend: str = "numpy", seed: int = 0,
) -> ValidationResult:
    """Full external-validation flow between two datasets."""
    A, B = align_by_gene(ds_a, ds_b)
    panel_a = select_panel(A, k=k, prescreen=prescreen, method=method, backend=backend, seed=seed)
    panel_b = select_panel(B, k=k, prescreen=prescreen, method=method, backend=backend, seed=seed)
    auc_b, _ = external_auc(A, B, panel_a, seed=seed)
    auc_a, _ = external_auc(A, A, panel_a, seed=seed)
    overlap = sorted(set(panel_a) & set(panel_b))
    return ValidationResult(
        panel_a=panel_a, panel_b=panel_b, auc_b=auc_b, auc_a_selfref=auc_a,
        overlap=overlap, n_common_genes=A.n_genes,
    )


# ---------------------------------------------------------------------------
# Evidence-strengthening analyses (bootstrap CI, permutation test, stability,
# per-solver external comparison) — for a more defensible manuscript.
# ---------------------------------------------------------------------------

def _fit_predict(ds_train, ds_test, panel_genes, seed=0):
    """Fit logistic on train panel, return (y_test, prob_test, genes_used)."""
    from sklearn.linear_model import LogisticRegression
    gt = {g: i for i, g in enumerate(ds_train.gene_names)}
    ge = {g: i for i, g in enumerate(ds_test.gene_names)}
    genes = [g for g in panel_genes if g in gt and g in ge]
    if not genes:
        raise ValueError("None of the panel genes are present in both datasets.")
    Xtr = _zscore(ds_train.X[:, [gt[g] for g in genes]])
    Xte = _zscore(ds_test.X[:, [ge[g] for g in genes]])
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(Xtr, ds_train.y)
    return np.asarray(ds_test.y), clf.predict_proba(Xte)[:, 1], genes


def bootstrap_external_auc(ds_train, ds_test, panel_genes, n_boot=2000, seed=0):
    """External AUC with a percentile 95% bootstrap CI (resampling the test cohort).

    Returns (auc, lo, hi, n_used_genes).
    """
    from sklearn.metrics import roc_auc_score
    y, prob, genes = _fit_predict(ds_train, ds_test, panel_genes, seed=seed)
    obs = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(roc_auc_score(y[idx], prob[idx]))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (float("nan"), float("nan"))
    return obs, lo, hi, len(genes)


def permutation_test_external_auc(ds_train, ds_test, panel_genes, n_perm=2000, seed=0):
    """One-sided permutation p-value that external AUC exceeds chance.

    The classifier is fixed; test labels are shuffled to build the null.
    Returns (auc_obs, p_value).
    """
    from sklearn.metrics import roc_auc_score
    y, prob, _ = _fit_predict(ds_train, ds_test, panel_genes, seed=seed)
    obs = float(roc_auc_score(y, prob))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if roc_auc_score(yp, prob) >= obs:
            ge += 1
    return obs, (1.0 + ge) / (n_perm + 1.0)


def selection_stability(ds: ExpressionDataset, k=8, prescreen=24, method="sa",
                        backend="numpy", n_boot=30, seed=0):
    """Bootstrap the discovery cohort, re-select each time, tally gene frequency.

    Returns a list of (gene, frequency-in-[0,1]) sorted by frequency descending.
    """
    from collections import Counter
    rng = np.random.default_rng(seed)
    n = ds.n_samples
    freq = Counter()
    done = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(ds.y[idx])) < 2:
            continue
        dsb = ExpressionDataset(X=ds.X[idx], y=ds.y[idx], gene_names=list(ds.gene_names))
        panel = select_panel(dsb, k=k, prescreen=prescreen, method=method,
                             backend=backend, seed=seed + b)
        for g in panel:
            freq[g] += 1
        done += 1
    done = max(done, 1)
    return sorted(((g, c / done) for g, c in freq.items()), key=lambda kv: -kv[1])


def solver_external_comparison(ds_train, ds_valid, k=8, prescreen=24,
                               backend="numpy", seed=0, n_boot=2000,
                               solvers=("rqaoa", "sa", "greedy", "lasso")):
    """For each solver: select a panel on ds_train, report external AUC (+CI) on ds_valid.

    Directly addresses "what does the quantum solver buy?" by showing whether the
    RQAOA panel generalizes on par with classical-solver panels. Returns a list of
    dicts: {solver, n_genes, auc, ci_lo, ci_hi}.
    """
    A, B = align_by_gene(ds_train, ds_valid)
    rows = []
    for s in solvers:
        panel = select_panel(A, k=k, prescreen=prescreen, method=s, backend=backend, seed=seed)
        auc, lo, hi, ng = bootstrap_external_auc(A, B, panel, n_boot=n_boot, seed=seed)
        rows.append({"solver": s, "n_genes": ng, "auc": auc, "ci_lo": lo, "ci_hi": hi})
    return rows
