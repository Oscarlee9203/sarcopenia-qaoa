"""
Recursive QAOA (RQAOA) with variable elimination + parameter transfer
(proposal section 5.5).

RQAOA tackles instances too large for a direct statevector solve, and — as the
Stage 0 benchmark showed — instances where a fixed shallow QAOA simply fails to
optimize as the problem grows. Instead of trusting a full-problem bitstring, it
runs shallow QAOA only to read the strongest one- or two-body correlation,
eliminates that variable by substitution, and recurses on the smaller problem
until the residual is small enough to solve exactly, then back-substitutes.

Two features make this robust and fast enough for the tens-of-qubits regime on
a DGX B200:

* **Parameter transfer (warm start).** With the number of layers ``p`` fixed,
  the QAOA parameter vector has the same length every round, so the optimized
  angles from one round initialize the next. Re-optimization happens only every
  ``reopt_every`` rounds; other rounds reuse the transferred angles and just
  resample — this is what keeps a 28-qubit run tractable.
* **Sampling-based correlations.** Correlations are estimated from measurement
  samples, so memory scales with ``shots`` rather than ``2**n``. On the CUDA-Q
  backend this runs on the GPU and reaches far larger n than the CPU path.
"""

from __future__ import annotations

import numpy as np

from .qubo import QUBO
from .qaoa import solve_qaoa, numpy_qaoa_correlations, _try_cudaq
from .baselines import solve_bruteforce


def _estimate_correlations(qubo, params, p, backend, target, shots):
    """Backend-aware <Z_i> / <Z_i Z_j> estimation for the current subproblem."""
    if backend == "cudaq":
        from .qaoa_cudaq import cudaq_qaoa_correlations

        return cudaq_qaoa_correlations(qubo, params, p, target=target, shots=shots)
    return numpy_qaoa_correlations(qubo, params)


def solve_rqaoa(
    qubo: QUBO,
    n_cutoff: int = 14,
    p: int = 2,
    backend: str = "auto",
    target: str = "nvidia",
    shots: int = 3000,
    first_restarts: int = 4,
    reopt_restarts: int = 1,
    reopt_every: int = 2,
    maxiter: int = 100,
    seed: int = 0,
    verbose: bool = False,
):
    """Solve a QUBO by recursive variable elimination with parameter transfer.

    Each round: (re)optimize shallow QAOA angles only every ``reopt_every``
    rounds (warm-started from the previous round's angles), estimate the
    strongest one-/two-body correlation from samples, eliminate that variable,
    and recurse until <= ``n_cutoff`` variables remain, then solve exactly and
    back-substitute.

    Parameters
    ----------
    n_cutoff : residual size solved exactly by brute force.
    p : QAOA layers for the inner solves (shallow, e.g. 1, is typical for RQAOA).
    backend : "auto" | "numpy" | "cudaq" (inner QAOA + correlation backend).
    target : CUDA-Q target when backend resolves to cudaq.
    shots : samples used to estimate correlations each round.
    first_restarts : restarts for the very first optimization (cold start).
    reopt_restarts : restarts when re-optimizing later (warm-started).
    reopt_every : re-optimize the angles every this many rounds; other rounds
        reuse the transferred angles and only resample.
    maxiter : COBYLA iterations per optimization.

    Returns (x, energy) with x a 0/1 array over the ORIGINAL variables.
    """
    have_cudaq = _try_cudaq()
    if backend == "cudaq" and not have_cudaq:
        raise RuntimeError(
            "backend='cudaq' requested but cudaq is not importable. Install "
            "cuda-quantum-cu12 (verify: python -c 'import cudaq'), or use "
            "backend='numpy' (pre-screen to <=22 qubits)."
        )
    resolved_backend = "cudaq" if (backend in ("auto", "cudaq") and have_cudaq) else "numpy"
    if resolved_backend == "cudaq":      # the measurement shots follow the seed, so that a run can be repeated exactly
        import cudaq
        from .qaoa_cudaq import _ensure_target
        _ensure_target(cudaq, target)
        cudaq.set_random_seed(int(seed))

    n0 = qubo.n
    # active[i] = original index; substitutions record how eliminated vars map.
    active = list(range(n0))
    Q = qubo.Q.copy()
    offset = qubo.offset
    # relation: (removed_orig, ref_orig_or_None, sign_or_value)
    substitutions = []

    params = None
    round_idx = 0
    while len(active) > n_cutoff:
        cur = QUBO(Q=Q, offset=offset)

        # (Re)optimize angles on a warm-start schedule; otherwise transfer them.
        if params is None or (round_idx % reopt_every == 0):
            res = solve_qaoa(
                cur, p=p,
                n_restarts=(first_restarts if params is None else reopt_restarts),
                maxiter=maxiter, seed=seed + round_idx, backend=backend,
                cudaq_target=target, init_params=params,
            )
            params = res.params
        if verbose:
            print(f"  RQAOA round {round_idx}: n={len(active)} backend={resolved_backend}")

        single, corr = _estimate_correlations(cur, params, p, resolved_backend, target, shots)

        # Find strongest correlation (two-body vs one-body).
        abs_corr = np.abs(corr)
        i, j = np.unravel_index(np.argmax(abs_corr), abs_corr.shape)
        best_two = abs_corr[i, j]
        k = int(np.argmax(np.abs(single)))
        best_one = abs(single[k])

        m = len(active)
        if best_one >= best_two:
            # Fix variable k to its most likely value: z_k = sign(<Z_k>).
            zk = 1.0 if single[k] >= 0 else -1.0
            xk = int((1 - zk) / 2)  # x = (1 - z)/2
            substitutions.append(("fix", active[k], xk))
            keep = [t for t in range(m) if t != k]
            offset = _reduced_offset_fix(Q, offset, k, xk)
            Q = _reduce_fix(Q, k, xk)
            active = [active[t] for t in keep]
        else:
            # Correlate j to i: z_j = s * z_i  =>  x_j = x_i if s=+1 else 1 - x_i.
            s = 1.0 if corr[i, j] >= 0 else -1.0
            substitutions.append(("link", active[j], active[i], s))
            Q, offset = _reduce_link(Q, offset, i, j, s)
            keep = [t for t in range(m) if t != j]
            active = [active[t] for t in keep]

        round_idx += 1

    # Solve the small residual exactly.
    x_small, _ = solve_bruteforce(QUBO(Q=Q, offset=offset))
    x_active = {active[t]: int(x_small[t]) for t in range(len(active))}

    # Back-substitute in reverse order.
    x_full = dict(x_active)
    for sub in reversed(substitutions):
        if sub[0] == "fix":
            _, orig, xv = sub
            x_full[orig] = xv
        else:
            _, j_orig, i_orig, s = sub
            xi = x_full[i_orig]
            x_full[j_orig] = xi if s > 0 else 1 - xi

    x = np.array([x_full[i] for i in range(n0)], dtype=int)
    return x, float(qubo.energy(x))


def _sym(Q):
    return np.triu(Q, 1) + np.triu(Q, 1).T + np.diag(np.diagonal(Q))


def _reduce_fix(Q, k, xk):
    """Return reduced Q after fixing variable k to xk (0/1)."""
    n = Q.shape[0]
    S = _sym(Q)
    diag = np.diagonal(S).copy()
    keep = [t for t in range(n) if t != k]
    if xk == 1:
        # x_k x_j term -> linear on x_j; x_k linear -> constant (handled in offset)
        for j in keep:
            diag[j] += S[k, j]
    newn = len(keep)
    newQ = np.zeros((newn, newn))
    for a, ta in enumerate(keep):
        newQ[a, a] = diag[ta]
        for b in range(a + 1, newn):
            tb = keep[b]
            newQ[a, b] = S[ta, tb]
    return newQ


def _reduced_offset_fix(Q, offset, k, xk):
    S = _sym(Q)
    if xk == 1:
        offset = offset + np.diagonal(S)[k]
    return float(offset)


def _reduce_link(Q, offset, i, j, s):
    """Substitute z_j = s z_i (i.e. x_j = x_i if s>0 else 1-x_i) and drop j."""
    n = Q.shape[0]
    S = _sym(Q)
    diag = np.diagonal(S).copy()
    # Work in x-space substitution.
    # x_j = x_i           (s > 0)
    # x_j = 1 - x_i       (s < 0)
    keep = [t for t in range(n) if t != j]

    if s > 0:
        # linear_j * x_j -> linear_j * x_i
        diag[i] += diag[j]
        # pair (i,j): x_i x_j = x_i  -> linear on x_i
        diag[i] += S[i, j]
        # pair (j,t) for t != i -> (i,t)
        for t in keep:
            if t == i:
                continue
            S[i, t] += S[j, t]
            S[t, i] = S[i, t]
    else:
        # x_j = 1 - x_i
        # linear_j * x_j = linear_j - linear_j x_i
        offset += diag[j]
        diag[i] -= diag[j]
        # pair (i,j): x_i x_j = x_i(1 - x_i) = x_i - x_i = 0  (x_i^2=x_i) -> 0
        # actually x_i x_j = x_i - x_i^2 = 0; contributes nothing
        # pair (j,t): x_j x_t = (1 - x_i) x_t = x_t - x_i x_t
        for t in keep:
            if t == i:
                continue
            diag[t] += S[j, t]
            S[i, t] -= S[j, t]
            S[t, i] = S[i, t]

    newn = len(keep)
    newQ = np.zeros((newn, newn))
    for a, ta in enumerate(keep):
        newQ[a, a] = diag[ta]
        for b in range(a + 1, newn):
            tb = keep[b]
            newQ[a, b] = S[ta, tb]
    return newQ, float(offset)
