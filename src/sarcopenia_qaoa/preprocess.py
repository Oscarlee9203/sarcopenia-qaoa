"""
Preprocessing and feature pre-screening (proposal sections 5.2).

In the real pipeline this stage is GPU-accelerated with RAPIDS (cuDF/cuML):
QC filtering, log transform, standardization, batch-effect correction, then a
coarse univariate/variance/GWAS pre-screen that shrinks tens of thousands of
genes down to the tens-to-hundreds that a quantum simulation can handle.

Here we implement CPU-friendly equivalents with numpy/scipy so the same logic
runs anywhere; the GPU path can be dropped in behind the same function names.
"""

from __future__ import annotations

import numpy as np

from .data import ExpressionDataset


def preprocess(
    ds: ExpressionDataset,
    log_transform: bool = False,
    standardize: bool = True,
    variance_floor: float = 1e-8,
) -> ExpressionDataset:
    """Standardize expression and drop (near-)constant genes.

    Parameters
    ----------
    log_transform : apply log1p (use for count-like data; off for the synthetic
        Gaussian demo).
    standardize : z-score each gene to zero mean / unit variance.
    variance_floor : genes with variance below this are dropped.
    """
    X = ds.X.astype(float, copy=True)
    if log_transform:
        X = np.log1p(np.clip(X, a_min=0.0, a_max=None))

    var = X.var(axis=0)
    keep = var > variance_floor
    if not np.all(keep):
        ds = ds.subset(np.where(keep)[0])
        X = ds.X.astype(float, copy=True)
        if log_transform:
            X = np.log1p(np.clip(X, a_min=0.0, a_max=None))

    if standardize:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        X = (X - mu) / sd

    return ExpressionDataset(
        X=X,
        y=ds.y.copy(),
        gene_names=list(ds.gene_names),
        informative=ds.informative,
        redundant=ds.redundant,
        gwas_prior=ds.gwas_prior,
    )


def _univariate_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Welch t-like| separation score per gene between the two classes."""
    y = np.asarray(y)
    a = X[y == 1]
    b = X[y == 0]
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0) + 1e-12, b.var(0) + 1e-12
    denom = np.sqrt(va / max(len(a), 1) + vb / max(len(b), 1))
    denom[denom == 0] = 1.0
    return np.abs(ma - mb) / denom


def prescreen_features(
    ds: ExpressionDataset,
    n_keep: int = 14,
    gwas_weight: float = 0.5,
) -> ExpressionDataset:
    """Coarse pre-screen down to ``n_keep`` genes.

    Ranks genes by a blend of univariate case/control separation and the GWAS
    genetic prior (proposal 5.2), then keeps the top ``n_keep``. ``n_keep``
    should be small enough that the resulting QUBO fits the quantum-simulation
    qubit budget (one qubit per candidate gene).
    """
    uni = _univariate_scores(ds.X, ds.y)
    uni = uni / (uni.max() + 1e-12)

    if ds.gwas_prior is not None and gwas_weight > 0:
        prior = ds.gwas_prior / (ds.gwas_prior.max() + 1e-12)
        score = (1 - gwas_weight) * uni + gwas_weight * prior
    else:
        score = uni

    n_keep = min(n_keep, ds.n_genes)
    top = np.argsort(score)[::-1][:n_keep]
    top = np.sort(top)
    return ds.subset(top)
