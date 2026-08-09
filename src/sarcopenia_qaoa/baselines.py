"""
Classical baselines for the quantum-vs-classical comparison (proposal 5.5).

* solve_bruteforce         -- exact QUBO minimum (small n only)
* solve_simulated_annealing-- SA over the QUBO energy landscape
* solve_greedy_mrmr        -- classic greedy max-relevance/min-redundancy
* solve_lasso              -- L1-regularized logistic regression selection

All selection solvers return a 0/1 numpy array over genes so they can be scored
with the same ``evaluate`` utilities as the QAOA solution.
"""

from __future__ import annotations

import itertools

import numpy as np

from .qubo import QUBO


def solve_bruteforce(qubo: QUBO):
    """Exact QUBO minimizer by enumeration. Only for small n (<= ~22)."""
    n = qubo.n
    if n > 22:
        raise ValueError(f"n={n} too large for brute force")
    best_x, best_e = None, np.inf
    diag = np.diagonal(qubo.Q)
    Qu = np.triu(qubo.Q, k=1)
    for bits in itertools.product([0, 1], repeat=n):
        x = np.array(bits, dtype=float)
        e = float(diag @ x + x @ Qu @ x + qubo.offset)
        if e < best_e:
            best_e, best_x = e, x
    return best_x.astype(int), best_e


def solve_simulated_annealing(
    qubo: QUBO,
    n_sweeps: int = 2000,
    n_restarts: int = 20,
    t_start: float = 5.0,
    t_end: float = 0.05,
    seed: int = 0,
):
    """Simulated annealing over the QUBO. Returns (x, energy)."""
    rng = np.random.default_rng(seed)
    n = qubo.n
    diag = np.diagonal(qubo.Q).astype(float)
    Qsym = np.triu(qubo.Q, k=1)
    Qsym = Qsym + Qsym.T  # symmetric for fast delta-energy computation

    best_x, best_e = None, np.inf
    temps = np.geomspace(t_start, t_end, n_sweeps)

    for _ in range(n_restarts):
        x = rng.integers(0, 2, size=n).astype(float)
        for T in temps:
            i = rng.integers(0, n)
            # delta E for flipping bit i
            s = 1.0 - 2.0 * x[i]  # +1 if 0->1, -1 if 1->0
            delta = s * (diag[i] + Qsym[i] @ x)
            if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-9)):
                x[i] = 1.0 - x[i]
        e = qubo.energy(x)
        if e < best_e:
            best_e, best_x = e, x.copy()
    return best_x.astype(int), float(best_e)


def solve_greedy_mrmr(relevance: np.ndarray, redundancy: np.ndarray, k: int):
    """Greedy mRMR selection of k genes. Returns 0/1 array."""
    rel = np.asarray(relevance, dtype=float)
    rel = rel / (rel.max() + 1e-12)
    R = np.asarray(redundancy, dtype=float)
    R = R / (R.max() + 1e-12)
    n = rel.shape[0]
    selected = [int(np.argmax(rel))]
    while len(selected) < min(k, n):
        best_j, best_score = None, -np.inf
        for j in range(n):
            if j in selected:
                continue
            redundancy_term = np.mean([R[j, s] for s in selected])
            score = rel[j] - redundancy_term
            if score > best_score:
                best_score, best_j = score, j
        selected.append(best_j)
    x = np.zeros(n, dtype=int)
    x[selected] = 1
    return x


def solve_lasso(X: np.ndarray, y: np.ndarray, k: int, seed: int = 0):
    """L1-logistic-regression feature selection, trimmed to ~k genes.

    Returns a 0/1 array. Requires scikit-learn; raises otherwise.
    """
    from sklearn.linear_model import LogisticRegression

    n = X.shape[1]
    # Sweep C to get roughly k non-zero coefficients.
    best_x = np.zeros(n, dtype=int)
    for C in np.geomspace(0.01, 10.0, 25):
        clf = LogisticRegression(
            penalty="l1", solver="liblinear", C=C, random_state=seed, max_iter=500
        )
        clf.fit(X, y)
        coef = np.abs(clf.coef_.ravel())
        nz = int((coef > 1e-8).sum())
        if nz >= k:
            top = np.argsort(coef)[::-1][:k]
            best_x = np.zeros(n, dtype=int)
            best_x[top] = 1
            return best_x
        if nz > int(best_x.sum()):
            best_x = (coef > 1e-8).astype(int)
    return best_x
