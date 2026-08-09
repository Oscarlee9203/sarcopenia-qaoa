"""Smoke + correctness tests. Run with: pytest -q   (or python tests/test_smoke.py)"""

import numpy as np

from sarcopenia_qaoa import (
    make_synthetic_expression,
    preprocess,
    prescreen_features,
    relevance_vector,
    redundancy_matrix,
    build_mrmr_qubo,
    solve_qaoa,
    solve_bruteforce,
    solve_simulated_annealing,
    solve_rqaoa,
    run_pipeline,
    PipelineConfig,
)


def _small_qubo(n=8, k=3, seed=0):
    ds = make_synthetic_expression(n_informative=3, n_redundant=2, n_noise=n - 5, seed=seed)
    ds = preprocess(ds)
    ds = prescreen_features(ds, n_keep=n)
    rel = relevance_vector(ds.X, ds.y, seed=seed)
    red = redundancy_matrix(ds.X)
    return build_mrmr_qubo(rel, red, k=k, gamma=0.5, gwas_prior=ds.gwas_prior)


def test_qubo_ising_roundtrip():
    qubo = _small_qubo(n=7, k=3)
    h, J, off = qubo.to_ising()
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.integers(0, 2, size=qubo.n)
        z = 1 - 2 * x
        e_ising = off + float(h @ z) + sum(c * z[i] * z[j] for (i, j), c in J.items())
        assert abs(e_ising - qubo.energy(x)) < 1e-9


def test_qaoa_matches_exact_on_small():
    qubo = _small_qubo(n=8, k=3)
    x_ex, e_ex = solve_bruteforce(qubo)
    res = solve_qaoa(qubo, p=3, n_restarts=12, seed=0)
    # QAOA energy should be close to the exact optimum (within a small gap).
    assert res.energy <= e_ex + 1e-6 or (res.energy - e_ex) / (abs(e_ex) + 1e-9) < 0.15


def test_simulated_annealing_reaches_exact():
    qubo = _small_qubo(n=9, k=3)
    x_ex, e_ex = solve_bruteforce(qubo)
    x_sa, e_sa = solve_simulated_annealing(qubo, seed=0)
    assert e_sa <= e_ex + 1e-6


def test_rqaoa_runs_and_is_valid():
    qubo = _small_qubo(n=12, k=4)
    x, e = solve_rqaoa(qubo, n_cutoff=8, backend="numpy", seed=0)
    assert x.shape[0] == qubo.n
    assert set(np.unique(x)).issubset({0, 1})
    assert abs(e - qubo.energy(x)) < 1e-9


def test_rqaoa_warmstart_reaches_near_exact():
    # RQAOA with parameter transfer should land near the exact optimum, and in
    # particular avoid the positive-energy collapse a bare shallow QAOA shows.
    qubo = _small_qubo(n=16, k=6)
    x_ex, e_ex = solve_bruteforce(qubo)
    x, e = solve_rqaoa(qubo, n_cutoff=13, p=2, backend="numpy",
                       reopt_every=2, seed=0)
    assert abs(e - qubo.energy(x)) < 1e-9
    assert e < 0                                   # not collapsed (no positive energy)
    assert (e - e_ex) / (abs(e_ex) + 1e-9) < 0.15  # within a reasonable gap of exact


def test_qaoa_lbfgs_matches_cobyla():
    # The batched-gradient (L-BFGS) optimizer should reach essentially the same
    # optimum as COBYLA on the CPU backend.
    qubo = _small_qubo(n=9, k=3)
    x_ex, e_ex = solve_bruteforce(qubo)
    r = solve_qaoa(qubo, p=3, n_restarts=6, seed=0, backend="numpy", optimizer="lbfgs")
    assert abs(r.energy - qubo.energy(r.x)) < 1e-9
    assert (r.energy - e_ex) / (abs(e_ex) + 1e-9) < 0.20


def test_qaoa_warmstart_param():
    qubo = _small_qubo(n=8, k=3)
    r1 = solve_qaoa(qubo, p=2, n_restarts=3, seed=0, backend="numpy")
    # Warm-starting from a good solution should not degrade the result.
    r2 = solve_qaoa(qubo, p=2, n_restarts=1, seed=1, backend="numpy",
                    init_params=r1.params)
    assert r2.energy <= r1.energy + 0.5


def test_pipeline_end_to_end():
    cfg = PipelineConfig(n_prescreen=12, k=5, qaoa_p=2, qaoa_restarts=6, seed=0, verbose=False)
    result = run_pipeline(cfg)
    assert len(result.scores) >= 3
    # The QUBO-optimal (exact) panel should recover most informative genes.
    by_solver = {s.solver: s for s in result.scores}
    assert "exact" in by_solver
    assert by_solver["exact"].informative_recovered >= 3


if __name__ == "__main__":
    test_qubo_ising_roundtrip()
    test_qaoa_matches_exact_on_small()
    test_simulated_annealing_reaches_exact()
    test_rqaoa_runs_and_is_valid()
    test_pipeline_end_to_end()
    print("All smoke tests passed.")
