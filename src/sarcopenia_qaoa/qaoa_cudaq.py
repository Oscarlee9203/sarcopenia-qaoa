"""
Real CUDA-Q QAOA backend for GPU / DGX B200 execution (proposal section 5.5).

Unlike the NumPy statevector backend in ``qaoa.py`` (which runs the whole
circuit on CPU), this module builds an actual parameterized QAOA **kernel** with
CUDA-Q and evaluates it on an NVIDIA GPU simulation target (cuStateVec via the
``nvidia`` / ``nvidia-mgpu`` targets, or cuTensorNet via ``tensornet``).

Circuit (per layer l):
    cost layer   exp(-i gamma_l C),  C = sum_i h_i Z_i + sum_{<i,j>} J_ij Z_i Z_j
                 -> rz(2 gamma h_i) and CX-rz-CX for exp(-i gamma J_ij Z_i Z_j)
    mixer layer  exp(-i beta_l sum_i X_i)  ->  rx(2 beta)

The angle vector ``theta`` packs [gamma_0..gamma_{p-1}, beta_0..beta_{p-1}] as a
single kernel argument so that a *batch* of angle vectors can be broadcast to
``cudaq.observe`` in one submission (see ``_batched_expectations``). Batching is
what removes the launch-bound overhead: a finite-difference gradient step sends
(1 + 4*p) circuits in a single GPU call instead of one call per evaluation.

Requires ``cudaq``. Import is guarded so the rest of the package works without it.
"""

from __future__ import annotations

import numpy as np

from .qubo import QUBO
from .qaoa import QAOAResult, batch_optimize


def cudaq_available() -> bool:
    try:
        import cudaq  # noqa: F401

        return True
    except Exception:
        return False


def _ising_edges(qubo: QUBO):
    """Return (hz, jc, jq1, jq2, ising_offset) as plain Python lists/floats."""
    h, J, offset = qubo.to_ising()
    hz = [float(v) for v in h]
    jq1, jq2, jc = [], [], []
    for (i, j), c in J.items():
        jq1.append(int(i))
        jq2.append(int(j))
        jc.append(float(c))
    return hz, jc, jq1, jq2, float(offset)


# Build the (fully parameterized) kernel once and only switch targets when they
# change: repeated JIT compilation / target churn is slow and leaks host memory
# across the many calls RQAOA and the optimizer make.
_KERNEL_CACHE = None
_TARGET_CACHE = None


def _get_kernel(cudaq):
    global _KERNEL_CACHE
    if _KERNEL_CACHE is None:
        _KERNEL_CACHE = _make_qaoa_kernel(cudaq)
    return _KERNEL_CACHE


def _ensure_target(cudaq, target):
    global _TARGET_CACHE
    if _TARGET_CACHE != target:
        cudaq.set_target(target)
        _TARGET_CACHE = target


def _make_qaoa_kernel(cudaq):
    """Build and return the parameterized QAOA kernel (cudaq must be imported)."""

    @cudaq.kernel
    def qaoa_kernel(
        n_qubits: int,
        layers: int,
        theta: list[float],          # [gamma_0..gamma_{p-1}, beta_0..beta_{p-1}]
        hz_: list[float],
        jc_: list[float],
        jq1_: list[int],
        jq2_: list[int],
        n_edges_: int,
    ):
        q = cudaq.qvector(n_qubits)
        h(q)  # uniform superposition |+>^n
        for l in range(layers):
            g = theta[l]
            for i in range(n_qubits):
                rz(2.0 * g * hz_[i], q[i])          # cost: single-qubit Z
            for e in range(n_edges_):                # cost: ZZ via CX-RZ-CX
                a = jq1_[e]
                b = jq2_[e]
                x.ctrl(q[a], q[b])
                rz(2.0 * g * jc_[e], q[b])
                x.ctrl(q[a], q[b])
            bb = theta[layers + l]
            for i in range(n_qubits):
                rx(2.0 * bb, q[i])                   # mixer

    return qaoa_kernel


def _build_hamiltonian(cudaq, hz, jc, jq1, jq2, n, n_edges):
    from cudaq import spin

    hamiltonian = spin.z(0) * 0.0
    for i in range(n):
        if hz[i] != 0.0:
            hamiltonian += hz[i] * spin.z(i)
    for e in range(n_edges):
        hamiltonian += jc[e] * spin.z(jq1[e]) * spin.z(jq2[e])
    return hamiltonian


def _batched_expectations(cudaq, kernel, hamiltonian, n, p, theta_rows,
                          hz, jc, jq1, jq2, n_edges):
    """Expectation of the cost Hamiltonian for a batch of angle vectors.

    Tries CUDA-Q argument broadcasting (one GPU submission for the whole batch);
    if the installed CUDA-Q version does not broadcast this argument shape, it
    falls back to a per-row loop. Either way returns a 1-D numpy array.
    """
    rows = [np.asarray(t, dtype=float) for t in theta_rows]
    try:
        batch = np.asarray(rows, dtype=float)                 # (B, 2p)
        results = cudaq.observe(
            kernel, hamiltonian, n, p, batch, hz, jc, jq1, jq2, n_edges
        )
        if isinstance(results, (list, tuple)):
            return np.array([r.expectation() for r in results], dtype=float)
        # Single result returned unexpectedly -> treat as non-batched.
        raise TypeError("observe did not broadcast")
    except Exception:
        out = np.empty(len(rows))
        for k, t in enumerate(rows):
            res = cudaq.observe(
                kernel, hamiltonian, n, p, [float(v) for v in t],
                hz, jc, jq1, jq2, n_edges,
            )
            out[k] = float(res.expectation())
        return out


def cudaq_qaoa_correlations(qubo: QUBO, params, p: int, target: str = "nvidia",
                            shots: int = 3000):
    """Estimate <Z_i> and <Z_i Z_j> from GPU samples of the QAOA state.

    Memory scales with ``shots`` (not 2**n), so this is the RQAOA correlation
    path that reaches the tens-of-qubits regime on a DGX B200. Returns
    (single, corr) with corr symmetric and zero-diagonal.
    """
    import cudaq

    n = qubo.n
    hz, jc, jq1, jq2, _off = _ising_edges(qubo)
    n_edges = len(jc)
    _ensure_target(cudaq, target)
    kernel = _get_kernel(cudaq)

    theta = [float(v) for v in params]
    counts = cudaq.sample(
        kernel, n, p, theta, hz, jc, jq1, jq2, n_edges, shots_count=shots
    )

    single = np.zeros(n)
    corr = np.zeros((n, n))
    total = 0
    for bitstring, cnt in counts.items():
        b = np.array([int(c) for c in bitstring], dtype=float)
        z = 1.0 - 2.0 * b
        w = float(cnt)
        total += w
        single += w * z
        corr += w * np.outer(z, z)
    if total > 0:
        single /= total
        corr /= total
    np.fill_diagonal(corr, 0.0)
    return single, corr


def solve_qaoa_cudaq(
    qubo: QUBO,
    p: int = 3,
    n_restarts: int = 8,
    maxiter: int = 200,
    seed: int = 0,
    target: str = "nvidia",
    shots: int = 5000,
    top_m: int = 32,
    init_params=None,
    optimizer: str = "cobyla",
) -> QAOAResult:
    """Solve a QUBO with a real CUDA-Q QAOA kernel on a GPU simulation target.

    optimizer:
        "cobyla" -- gradient-free, one observe per step (launch-bound baseline).
        "lbfgs"  -- L-BFGS on batched finite-difference gradients: each step is a
            single batched observe of (1 + 4*p) circuits, cutting GPU launches.

    Returns QAOAResult with backend="cudaq:<target>".
    """
    import cudaq

    n = qubo.n
    hz, jc, jq1, jq2, _off = _ising_edges(qubo)
    n_edges = len(jc)

    try:
        _ensure_target(cudaq, target)
    except Exception as e:  # pragma: no cover - depends on hardware
        raise RuntimeError(
            f"Could not set CUDA-Q target {target!r}: {e}. "
            "Try target='nvidia' (single GPU) or 'tensornet'."
        )

    hamiltonian = _build_hamiltonian(cudaq, hz, jc, jq1, jq2, n, n_edges)
    kernel = _get_kernel(cudaq)

    def expfn(theta_rows):
        return _batched_expectations(
            cudaq, kernel, hamiltonian, n, p, theta_rows, hz, jc, jq1, jq2, n_edges
        )

    best_params, best_fun, history = batch_optimize(
        expfn, p=p, n_restarts=n_restarts, maxiter=maxiter, seed=seed,
        init_params=init_params, method=optimizer,
    )

    # Read out the best bitstring from the final distribution.
    theta = [float(v) for v in best_params]
    counts = cudaq.sample(
        kernel, n, p, theta, hz, jc, jq1, jq2, n_edges, shots_count=shots
    )
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:top_m]
    best_x, best_e = None, np.inf
    for bitstring, _cnt in ranked:
        x = np.array([int(c) for c in bitstring], dtype=int)
        e = qubo.energy(x)
        if e < best_e:
            best_e, best_x = e, x

    return QAOAResult(
        x=best_x,
        energy=float(best_e),
        expectation=float(best_fun),
        params=np.asarray(best_params),
        p=p,
        backend=f"cudaq:{target}",
        history=history,
    )
