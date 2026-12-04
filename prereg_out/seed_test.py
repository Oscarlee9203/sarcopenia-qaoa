import hashlib, numpy as np, cudaq, sarcopenia_qaoa
from sarcopenia_qaoa.qubo import build_mrmr_qubo
from sarcopenia_qaoa.qaoa_cudaq import cudaq_qaoa_correlations
from sarcopenia_qaoa.rqaoa import solve_rqaoa
print("package:", sarcopenia_qaoa.__file__)
rng = np.random.default_rng(1); n = 24
rel = rng.uniform(0.05, 0.4, n); red = np.abs(np.corrcoef(rng.standard_normal((40, n)), rowvar=False)); np.fill_diagonal(red, 0.0)
q = build_mrmr_qubo(rel, red, k=8)
for s in (0, 1):
    x, e = solve_rqaoa(q, backend="cudaq", seed=s)
    print(f"rqaoa seed {s}: panel {''.join(str(int(v)) for v in x)} energy {e:.10f}")
cudaq.set_random_seed(5); a, c = cudaq_qaoa_correlations(q, [0.4, 0.3, 0.6, 0.2], 2)
print("correlations:", hashlib.sha256(np.round(np.concatenate([a, c.ravel()]), 12).tobytes()).hexdigest()[:16])
