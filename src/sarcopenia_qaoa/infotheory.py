"""
Information-theoretic quantities for the mRMR objective (proposal section 5.3).

* relevance  I(g_i ; y)     -- mutual information between gene i and the label
* redundancy R(g_i , g_j)   -- pairwise redundancy between genes

Continuous mutual information is estimated with scikit-learn's k-NN estimator
when available, with a robust binning fallback so the package still works with
only numpy present.
"""

from __future__ import annotations

import numpy as np

try:  # optional: better MI estimator
    from sklearn.feature_selection import mutual_info_classif  # type: ignore
    from sklearn.metrics import mutual_info_score  # type: ignore

    _HAVE_SKLEARN = True
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False


def _binned_mi(a: np.ndarray, b: np.ndarray, bins: int = 8) -> float:
    """Mutual information between two 1-D vectors via 2-D histogram (nats)."""
    a_bins = np.digitize(a, np.histogram_bin_edges(a, bins=bins)[1:-1])
    b_bins = np.digitize(b, np.histogram_bin_edges(b, bins=bins)[1:-1])
    joint = np.histogram2d(a_bins, b_bins, bins=(bins, bins))[0]
    joint = joint / joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (px @ py)[nz])))


def relevance_vector(X: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """I(g_i ; y) for every gene i. Higher = more informative about the label."""
    if _HAVE_SKLEARN:
        mi = mutual_info_classif(X, y, discrete_features=False, random_state=seed)
        return np.asarray(mi, dtype=float)
    return np.array([_binned_mi(X[:, i], y) for i in range(X.shape[1])])


def redundancy_matrix(X: np.ndarray, method: str = "correlation") -> np.ndarray:
    """Symmetric pairwise redundancy matrix R with zero diagonal.

    method="correlation": |Pearson r| between gene pairs (fast, default).
    method="mi": pairwise mutual information (slower, captures nonlinearity).
    """
    n = X.shape[1]
    if method == "correlation":
        c = np.corrcoef(X, rowvar=False)
        c = np.nan_to_num(c, nan=0.0)
        R = np.abs(c)
    elif method == "mi":
        R = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                m = _binned_mi(X[:, i], X[:, j])
                R[i, j] = R[j, i] = m
    else:  # pragma: no cover
        raise ValueError(f"unknown redundancy method: {method!r}")
    np.fill_diagonal(R, 0.0)
    return R
