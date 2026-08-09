"""
QAOA solver (proposal section 5.5).

The QUBO is mapped to an Ising cost Hamiltonian and solved with a p-layer QAOA
circuit (cost layer + transverse-field mixer). The default backend is a compact
**NumPy statevector simulator** that runs anywhere; an optional CUDA-Q backend
(matching the DGX B200 / cuQuantum stack in the proposal) is used automatically
when the `cudaq` package is importable.

For n qubits the statevector has 2**n amplitudes, so the NumPy backend is meant
for the tens-of-qubits regime after feature pre-screening (the proposal's design
point). Larger instances use the RQAOA driver in ``rqaoa.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .qubo import QUBO


@dataclass
class QAOAResult:
    x: np.ndarray                     # best bitstring found (0/1)
    energy: float                     # QUBO energy of x
    expectation: float               # <psi|C|psi> at optimal parameters
    params: np.ndarray               # optimized [gammas..., betas...]
    p: int                           # number of layers
    backend: str = "numpy"
    history: list = field(default_factory=list)


def _all_costs(qubo: QUBO) -> np.ndarray:
    """Cost value (QUBO energy) for every one of the 2**n basis states.

    Bit ordering: state index b has qubit q as bit ((b >> q) & 1), interpreted
    as x_q. Vectorized over all 2**n states.
    """
    n = qubo.n
    N = 1 << n
    idx = np.arange(N, dtype=np.int64)
    # int8 bit columns (N x n int8 ~ N*n bytes, vs N*n*8 for float) keep memory
    # modest; accumulate energy without ever materializing a float (N x n) matrix.
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    diag = np.diagonal(qubo.Q).astype(float)
    Qu = np.triu(qubo.Q, k=1)

    costs = np.full(N, float(qubo.offset))
    for i in range(n):
        if diag[i] != 0.0:
            costs += diag[i] * bits[:, i]
        row = Qu[i]
        for j in np.nonzero(row)[0]:
            costs += float(row[j]) * (bits[:, i] * bits[:, j])
    return costs


def _apply_mixer(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    """Apply exp(-i beta * sum_q X_q) to the statevector."""
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    psi = psi.reshape([2] * n)
    for q in range(n):
        psi = np.moveaxis(psi, q, 0)
        a0 = psi[0].copy()
        a1 = psi[1].copy()
        psi[0] = c * a0 + s * a1
        psi[1] = s * a0 + c * a1
        psi = np.moveaxis(psi, 0, q)
    return psi.reshape(-1)


def _qaoa_state(params: np.ndarray, costs: np.ndarray, n: int) -> np.ndarray:
    """Build the QAOA statevector for the given parameters."""
    p = len(params) // 2
    gammas = params[:p]
    betas = params[p:]
    N = 1 << n
    psi = np.full(N, 1.0 / np.sqrt(N), dtype=complex)
    for layer in range(p):
        psi = np.exp(-1j * gammas[layer] * costs) * psi  # cost layer (diagonal)
        psi = _apply_mixer(psi, betas[layer], n)          # mixer layer
    return psi


def numpy_qaoa_correlations(qubo: QUBO, params, max_qubits: int = 22):
    """Exact single- and two-qubit Z correlations of the QAOA state (CPU).

    Returns (single, corr) where single[i] = <Z_i> and corr[i,j] = <Z_i Z_j>
    (symmetric, zero diagonal). Computed one qubit/pair at a time so peak memory
    stays a small multiple of 2**n; for larger n use the CUDA-Q sampling path.
    """
    n = qubo.n
    if n > max_qubits:
        raise ValueError(
            f"n={n} exceeds the NumPy correlation limit ({max_qubits} qubits); "
            "use backend='cudaq' (sampling-based, memory-light) on a GPU."
        )
    costs = _all_costs(qubo)
    psi = _qaoa_state(np.asarray(params, dtype=float), costs, n)
    probs = np.abs(psi) ** 2
    idx = np.arange(1 << n, dtype=np.int64)

    z = [(1 - 2 * ((idx >> i) & 1)).astype(np.int8) for i in range(n)]  # n small int8 vecs
    single = np.array([float(probs @ z[i]) for i in range(n)])
    corr = np.zeros((n, n))
    for i in range(n):
        pzi = probs * z[i]
        for j in range(i + 1, n):
            corr[i, j] = corr[j, i] = float(pzi @ z[j])
    return single, corr


def _try_cudaq():
    try:
        import cudaq  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def batch_optimize(expfn, p, n_restarts, maxiter, seed, init_params=None,
                   method="cobyla", fd_eps=1e-3):
    """Optimize QAOA angles given a *batched* expectation function.

    ``expfn(rows)`` takes a list/array of angle vectors (each length 2*p) and
    returns a 1-D array of expectation values -- one GPU submission for the whole
    batch. This is the key to escaping the launch-bound regime: a gradient step
    evaluates the point plus all 4*p finite-difference shifts in a SINGLE call.

    method:
        "cobyla" -- gradient-free (one expectation per optimizer step); the
            original launch-bound baseline.
        "lbfgs"  -- L-BFGS-B on batched central finite-difference gradients;
            each step is one batched call of (1 + 4*p) circuits and converges in
            far fewer steps, so total GPU launches drop sharply.

    Returns (best_x, best_fun, history).
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    d = 2 * p

    def cobyla_obj(theta):
        return float(expfn([np.asarray(theta, dtype=float)])[0])

    def value_and_grad(theta):
        theta = np.asarray(theta, dtype=float)
        rows = [theta]
        for i in range(d):
            tp = theta.copy(); tp[i] += fd_eps
            tm = theta.copy(); tm[i] -= fd_eps
            rows.append(tp); rows.append(tm)
        vals = np.asarray(expfn(rows), dtype=float)   # ONE batched submission
        grad = np.array([(vals[1 + 2 * i] - vals[2 + 2 * i]) / (2 * fd_eps)
                         for i in range(d)])
        return float(vals[0]), grad

    best = None
    history = []
    for r in range(n_restarts):
        if r == 0 and init_params is not None:
            x0 = np.asarray(init_params, dtype=float)
        else:
            x0 = rng.uniform(0.0, np.pi, size=d)
        if method == "lbfgs":
            res = minimize(value_and_grad, x0, jac=True, method="L-BFGS-B",
                           options={"maxiter": maxiter})
        else:
            res = minimize(cobyla_obj, x0, method="COBYLA", options={"maxiter": maxiter})
        history.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
    return np.asarray(best.x), float(best.fun), history


def solve_qaoa(
    qubo: QUBO,
    p: int = 2,
    n_restarts: int = 8,
    maxiter: int = 200,
    seed: int = 0,
    backend: str = "auto",
    top_m: int = 16,
    cudaq_target: str = "nvidia",
    init_params=None,
    optimizer: str = "cobyla",
) -> QAOAResult:
    """Solve a QUBO with QAOA.

    Parameters
    ----------
    p : number of QAOA layers.
    n_restarts : random parameter restarts (multi-start; the proposal notes GPU
        acceleration makes multi-start sweeps feasible).
    maxiter : max iterations for the classical outer optimizer per restart.
    backend : "auto" | "numpy" | "cudaq".
        "cudaq" runs a real CUDA-Q QAOA kernel on a GPU simulation target
        (cuStateVec / cuTensorNet) -- the DGX B200 path.
        "numpy" runs the built-in CPU statevector simulator.
        "auto" uses CUDA-Q if it is importable, else NumPy.
    cudaq_target : CUDA-Q target when backend resolves to cudaq
        ("nvidia" | "nvidia-mgpu" | "tensornet").
    top_m : after optimization, return the lowest-energy bitstring among the
        top-m most probable basis states.
    init_params : optional warm-start parameter vector [gammas..., betas...] of
        length 2*p, used as the first restart's initial point (parameter
        transfer). The remaining restarts stay random.

    Returns
    -------
    QAOAResult
    """
    from scipy.optimize import minimize

    n = qubo.n

    # Route to the real CUDA-Q GPU backend when requested/available.
    use_cudaq = (backend in ("auto", "cudaq")) and _try_cudaq()
    if use_cudaq:
        from .qaoa_cudaq import solve_qaoa_cudaq

        return solve_qaoa_cudaq(
            qubo, p=p, n_restarts=n_restarts, maxiter=maxiter, seed=seed,
            target=cudaq_target, top_m=max(top_m, 32), init_params=init_params,
            optimizer=optimizer,
        )
    if backend == "cudaq":
        # Explicitly requested cudaq but it is not importable. Fail loudly rather
        # than silently running a memory-heavy CPU statevector (which OOM-kills
        # at 20+ qubits) — the caller expected the GPU.
        raise RuntimeError(
            "backend='cudaq' was requested but the cudaq package is not "
            "importable in this environment. Install cuda-quantum-cu12 and "
            "verify with `python -c \"import cudaq\"`, or use backend='numpy'."
        )

    if n > 22:
        raise ValueError(
            f"n={n} qubits is too large for the NumPy statevector simulator; "
            "pre-screen to <=22, use backend='cudaq' on a GPU, or use "
            "rqaoa.solve_rqaoa() with the cudaq backend."
        )

    resolved_backend = "numpy"
    costs = _all_costs(qubo)

    def expfn(rows):
        # Batched expectation over a list of angle vectors (CPU; loops the
        # statevector but exposes the same interface as the GPU batched path).
        out = np.empty(len(rows))
        for k, theta in enumerate(rows):
            psi = _qaoa_state(np.asarray(theta, dtype=float), costs, n)
            out[k] = float((np.abs(psi) ** 2) @ costs)
        return out

    best_x_params, best_fun, history = batch_optimize(
        expfn, p=p, n_restarts=n_restarts, maxiter=maxiter, seed=seed,
        init_params=init_params, method=optimizer,
    )

    # Read out the best bitstring from the final distribution.
    psi = _qaoa_state(best_x_params, costs, n)
    probs = np.abs(psi) ** 2
    cand = np.argsort(probs)[::-1][:top_m]
    best_state = min(cand, key=lambda b: costs[b])
    x = ((best_state >> np.arange(n)) & 1).astype(int)

    return QAOAResult(
        x=x,
        energy=float(qubo.energy(x)),
        expectation=float(best_fun),
        params=np.asarray(best_x_params),
        p=p,
        backend=resolved_backend,
        history=history,
    )
