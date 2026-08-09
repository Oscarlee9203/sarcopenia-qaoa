"""
QUBO construction and QUBO<->Ising conversion (proposal section 5.3 / 5.5).

Objective (minimize):

    H(x) = - alpha * sum_i I(g_i;y) x_i
           + beta  * sum_{i<j} R(g_i,g_j) x_i x_j
           + lam   * (sum_i x_i - k)^2
           - gamma * sum_i prior_i x_i          # GWAS genetic-prior fusion

with x_i in {0,1} indicating whether gene i is selected. Expanding the
cardinality penalty (using x_i^2 = x_i for binary x) gives a standard QUBO:
linear coefficients on the diagonal, pairwise coefficients off-diagonal, plus a
constant offset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class QUBO:
    """A QUBO with energy  E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + offset.

    ``Q`` is stored as a symmetric matrix: diagonal holds linear coefficients,
    off-diagonal ``Q[i, j]`` (i != j) holds the pairwise coefficient counted
    once as ``Q[i, j] x_i x_j`` (we use the upper triangle so the pair is not
    double counted).
    """

    Q: np.ndarray
    offset: float = 0.0

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    def energy(self, x: np.ndarray) -> float:
        """Energy of a single bitstring x (array of 0/1)."""
        x = np.asarray(x, dtype=float)
        lin = float(np.diagonal(self.Q) @ x)
        Qu = np.triu(self.Q, k=1)
        quad = float(x @ Qu @ x)
        return lin + quad + self.offset

    def to_ising(self):
        """Convert to Ising form: returns (h, J, offset).

        Uses x_i = (1 - z_i) / 2 with spins z_i in {+1, -1}. ``h`` is a length-n
        array of local fields; ``J`` is a dict {(i, j): coupling} for i < j.
        Energy in spin variables is  sum_i h_i z_i + sum_{i<j} J_ij z_i z_j + offset.
        """
        n = self.n
        Q = self.Q
        lin = np.diagonal(Q).astype(float)
        Qu = np.triu(Q, k=1)

        h = np.zeros(n)
        J = {}
        offset = self.offset

        # Linear x_i -> (1 - z_i)/2
        for i in range(n):
            offset += 0.5 * lin[i]
            h[i] += -0.5 * lin[i]

        # Quadratic x_i x_j -> (1 - z_i)(1 - z_j)/4
        for i in range(n):
            for j in range(i + 1, n):
                q = Qu[i, j]
                if q == 0:
                    continue
                offset += 0.25 * q
                h[i] += -0.25 * q
                h[j] += -0.25 * q
                J[(i, j)] = J.get((i, j), 0.0) + 0.25 * q

        return h, J, offset


def build_mrmr_qubo(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
    alpha: float = 1.0,
    beta: float = 1.0,
    lam: Optional[float] = None,
    gamma: float = 0.0,
    gwas_prior: Optional[np.ndarray] = None,
) -> QUBO:
    """Build the mRMR-style QUBO for selecting ~k genes.

    Parameters
    ----------
    relevance : (n,) I(g_i; y) values (will be normalized to [0, 1]).
    redundancy : (n, n) symmetric redundancy matrix (normalized to [0, 1]).
    k : target number of selected genes (soft constraint).
    alpha, beta : relevance / redundancy weights.
    lam : cardinality-penalty weight. If None, a sensible default is chosen so
        the penalty is comparable in scale to the relevance term.
    gamma : GWAS-prior weight (encourages selecting genes with genetic support).
    gwas_prior : (n,) non-negative per-gene prior; required if gamma > 0.

    Returns
    -------
    QUBO
    """
    rel = np.asarray(relevance, dtype=float)
    R = np.asarray(redundancy, dtype=float)
    n = rel.shape[0]

    # Normalize to comparable scales so weights are interpretable.
    rel = rel / (rel.max() + 1e-12)
    R = R / (R.max() + 1e-12)

    if lam is None:
        lam = alpha  # penalty scale comparable to relevance term

    Q = np.zeros((n, n))

    # Linear: -alpha * rel_i  (favor relevant genes -> lowers energy)
    diag = -alpha * rel

    # GWAS prior fusion: -gamma * prior_i
    if gamma > 0:
        if gwas_prior is None:
            raise ValueError("gamma > 0 requires gwas_prior")
        prior = np.asarray(gwas_prior, dtype=float)
        prior = prior / (prior.max() + 1e-12)
        diag = diag - gamma * prior

    # Pairwise redundancy: +beta * R_ij  (penalize picking redundant pairs)
    Qu = beta * np.triu(R, k=1)

    # Cardinality penalty lam * (sum_i x_i - k)^2
    #   = lam * [ sum_i (1 - 2k) x_i + 2 sum_{i<j} x_i x_j + k^2 ]
    diag = diag + lam * (1.0 - 2.0 * k)
    Qu = Qu + lam * 2.0 * np.triu(np.ones((n, n)), k=1)
    offset = lam * (k ** 2)

    Q[np.diag_indices(n)] = diag
    Q = Q + Qu
    return QUBO(Q=Q, offset=float(offset))
