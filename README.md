# Sarcopenia Gene Discovery via QAOA

A runnable reference implementation of the pipeline described in the proposal
**"Sarcopenia Gene Discovery via QAOA on DGX B200"** (Oscar, v1.0, July 2026).

It formulates skeletal-muscle **gene-subset selection** as an mRMR-style
**QUBO** (max-relevance / min-redundancy + a cardinality soft-constraint, with
optional GWAS genetic-prior fusion), converts it to an Ising Hamiltonian, and
solves it with **QAOA / RQAOA** — then compares against classical baselines
(exact solver, simulated annealing, greedy mRMR, LASSO).

> **Runs anywhere.** The default backend is a compact NumPy statevector QAOA
> simulator, so the whole pipeline runs on a laptop CPU with only `numpy` +
> `scipy`. The DGX B200 / CUDA-Q + cuQuantum GPU backend is auto-detected and
> used when available — no code changes needed.

This scaffold runs end-to-end on **synthetic** skeletal-muscle expression data
with a known ground truth, so you can objectively see whether each solver
recovers the truly informative, non-redundant gene panel. Swapping in real
GTEx / GEO / UK Biobank data means replacing one loader (see below).

---

## Quick start

```bash
# 1. Install (core deps only: numpy, scipy)
pip install -e .
#    Recommended extras (k-NN mutual information, LASSO baseline, CV-AUC scoring):
pip install -e ".[ml]"

# 2. Run the demo
python examples/run_demo.py

# 3. Run the tests
pip install -e ".[dev]"
pytest -q
```

### Example output

```
[1/5] Loading and preprocessing expression data ...
[2/5] Pre-screening 100 -> 14 genes ...
[3/5] Building mRMR QUBO (n=14, k=6) ...
[4/5] Solving with QAOA/RQAOA and classical baselines ...
[5/5] Evaluating panels ...

=== Solver comparison (sorted by QUBO energy; lower is better) ===
solver           #sel      QUBO E   CV AUC  info  redun
-------------------------------------------------------
exact               6     -3.3571    0.981     5      0
SimAnneal           6     -3.2380    0.973     5      0
LASSO               6     -2.6943    0.987     4      2
greedy-mRMR         6     -2.2108    0.984     4      2
QAOA(p=3,numpy)     5     -2.0653    0.963     3      0
```

- **QUBO E** — objective value being optimized (lower is better).
- **CV AUC** — 5-fold cross-validated discriminative power of the selected panel.
- **info** — ground-truth informative genes recovered (synthetic only; higher is better).
- **redun** — redundant duplicate genes included (lower is better).

Note QAOA and simulated annealing avoid the redundant duplicates (`redun = 0`)
that the marginal-ranking baselines (LASSO, greedy-mRMR) fall for — exactly the
"synergy vs. redundancy" advantage the proposal motivates. Deeper circuits
close the gap to the exact optimum:

```bash
python examples/run_demo.py --p 4 --restarts 24 --prescreen 12
# QAOA(p=4) recovers 5/6 informative genes and beats greedy-mRMR / LASSO on QUBO energy.
```

---

## The optimization problem (proposal §5.3)

Selecting the `k` genes that best discriminate sarcopenia while minimizing
mutual redundancy is modeled over binary variables `x_i ∈ {0,1}`:

```
minimize  H(x) = - α · Σ_i I(g_i; y) x_i          # relevance  (mutual info with label)
                 + β · Σ_{i<j} R(g_i, g_j) x_i x_j  # redundancy (pairwise)
                 + λ · (Σ_i x_i − k)²               # cardinality soft-constraint
                 - γ · Σ_i prior_i x_i              # GWAS genetic-prior fusion
```

This is a standard QUBO. `build_mrmr_qubo()` expands the cardinality penalty
into linear + quadratic terms and returns a `QUBO` object; `QUBO.to_ising()`
gives the `(h, J, offset)` Ising form that QAOA encodes as a cost Hamiltonian.
(Third-order interaction information → higher-order PCBO, per Q4Bio, is the
natural extension point.)

---

## Pipeline stages (proposal §5.1)

| Stage | Module | What it does |
|------|--------|--------------|
| 1. Preprocess | `preprocess.py` | standardize, drop constant genes, (log-transform) |
| 2. Pre-screen + info-theory | `preprocess.py`, `infotheory.py` | shrink to a qubit-feasible set; compute `I(g;y)` and redundancy matrix |
| 3. QUBO build | `qubo.py` | mRMR QUBO + GWAS-prior fusion; QUBO↔Ising |
| 4. Solve | `qaoa.py`, `rqaoa.py`, `baselines.py` | QAOA / RQAOA + exact / SA / greedy-mRMR / LASSO |
| 5. Evaluate | `evaluate.py` | QUBO energy, CV-AUC, ground-truth recovery, comparison table |

`pipeline.run_pipeline(PipelineConfig(...))` runs all five and returns a
`PipelineResult` with a `.report()` comparison table.

---

## Package layout

```
sarcopenia_qaoa/
├── README.md
├── pyproject.toml            # pip install -e .  (+ [ml] [dev] [gpu] extras)
├── requirements.txt
├── environment.yml           # conda env
├── src/sarcopenia_qaoa/
│   ├── data.py               # synthetic data + ExpressionDataset (real-data hook)
│   ├── preprocess.py         # normalization + GWAS-aware pre-screen
│   ├── infotheory.py         # mutual-info relevance + redundancy matrix
│   ├── qubo.py               # QUBO construction + Ising conversion
│   ├── qaoa.py               # NumPy statevector QAOA (+ CUDA-Q auto-detect)
│   ├── rqaoa.py              # recursive QAOA with variable elimination
│   ├── baselines.py          # exact / simulated annealing / greedy-mRMR / LASSO
│   ├── evaluate.py           # scoring + comparison table
│   └── pipeline.py           # end-to-end orchestration
├── examples/run_demo.py
└── tests/test_smoke.py       # incl. QAOA-vs-exact and Ising round-trip checks
```

---

## Using real data (GTEx / GEO / UK Biobank)

Everything downstream is data-agnostic. Provide a loader that returns an
`ExpressionDataset` and pass it to the pipeline:

```python
from sarcopenia_qaoa import ExpressionDataset, run_pipeline, PipelineConfig

def load_my_data() -> ExpressionDataset:
    # X: (samples, genes) expression;  y: 0/1 sarcopenia label
    # gene_names: list;  gwas_prior: optional per-gene weight from UKB GWAS
    return ExpressionDataset(X=X, y=y, gene_names=names, gwas_prior=prior)

run_pipeline(PipelineConfig(dataset_loader=load_my_data, n_prescreen=16, k=8))
```

Compliance: individual-level UK Biobank data require application/approval — the
proposal defaults to **public GWAS summary statistics** as the genetic prior.

### Ready-made real-data loaders (`data_real.py`)

`pip install -e ".[ml,bio]"` adds GEO/GTEx support. All loaders return an
`ExpressionDataset`, so preprocessing, QUBO, and QAOA/RQAOA are unchanged.

- `load_geo_series(gse_id, label_key, case_values, control_values, ...)` —
  downloads a GEO case/control muscle series (via GEOparse), pivots the sample
  values, labels samples from their characteristics, maps probes → gene symbols
  via the platform annotation, and collapses to a samples × genes matrix.
- `inspect_geo_characteristics(gse_id)` — print how a series labels its samples
  so you can choose `case_values` / `control_values`.
- `load_gtex_muscle(gct_path, sample_attributes_path, subject_phenotypes_path)` —
  build an old-vs-young skeletal-muscle dataset from local GTEx GCT files.
- `load_gwas_prior(path, gene_names)` — align a per-gene UK Biobank GWAS score
  table into the `gwas_prior` weight vector.

End-to-end example (two steps, since GEO metadata varies by series):

```bash
python examples/run_real_geo.py --gse GSE1428 --inspect          # see the labels
python examples/run_real_geo.py --gse GSE1428 --case senior old --control young \
    --backend cudaq --rqaoa --prescreen 24 --k 8                  # run on the GPU
```

---

## GPU / DGX B200 backend

There are two real QAOA backends:

- **`numpy`** — a CPU statevector simulator (default when `cudaq` is absent).
- **`cudaq`** — a real CUDA-Q QAOA *kernel* evaluated on an NVIDIA GPU
  simulation target (cuStateVec / cuTensorNet). This is the DGX B200 path.

The driver auto-selects `cudaq` when the `cudaq` package is importable, else
NumPy. Force a backend explicitly:

```bash
# single-GPU statevector (cuStateVec)
python examples/run_demo.py --backend cudaq --target nvidia        --prescreen 20

# multi-GPU statevector across the 8 Blackwell GPUs
python examples/run_demo.py --backend cudaq --target nvidia-mgpu   --prescreen 30

# tensor-network (cuTensorNet) for larger / sparser circuits
python examples/run_demo.py --backend cudaq --target tensornet     --prescreen 36
```

The NumPy backend holds `2**n` amplitudes so it targets the tens-of-qubits
regime after pre-screening; the CUDA-Q statevector/tensornet targets push
further, and `solve_rqaoa()` (recursive variable elimination) handles instances
beyond a single circuit. This matches the proposal's statevector →
tensor-network → RQAOA scaling strategy.

### Warm-started RQAOA (for larger / harder instances)

A fixed shallow QAOA degrades as the problem grows (see the Stage 0 benchmark).
`solve_rqaoa()` fixes this with **parameter transfer** (warm-started angles
carried across elimination rounds; re-optimized only every `reopt_every` rounds)
and **sampling-based correlations** (memory scales with shots, not `2**n`), so
it runs on the GPU at the tens-of-qubits scale. It only ever exact-solves the
small residual, so it cannot produce the positive-energy collapse a bare shallow
QAOA shows at 24+ qubits.

```bash
# warm-started RQAOA on the GPU at 24 and 28 qubits
python examples/run_demo.py --rqaoa --backend cudaq --target nvidia --prescreen 24 --k 8
python examples/run_demo.py --rqaoa --backend cudaq --target nvidia --prescreen 28 --k 8
```

Key knobs: `--rqaoa-p` (inner layers, default 2), `--rqaoa-cutoff` (residual
solved exactly, default 14), `--rqaoa-reopt-every` (re-optimization cadence,
default 2), `--rqaoa-shots` (correlation samples, default 3000).

### Measuring the real GPU speedup (launch-bound fix)

The default optimizer (COBYLA) issues one `cudaq.observe` per step — many small
GPU launches, so wall-clock is dominated by launch/host-round-trip overhead
rather than GPU compute. Passing `optimizer="lbfgs"` (or `--optimizer lbfgs`)
switches to L-BFGS on **batched** finite-difference gradients: each step sends
the point plus all `4*p` shift circuits in a single batched `observe`, cutting
the number of GPU launches sharply. `solve_qaoa(..., optimizer="lbfgs")` and
`solve_qaoa_cudaq(..., optimizer="lbfgs")` expose it; the batched path falls back
to a per-circuit loop if the installed CUDA-Q build doesn't broadcast the batch.

`examples/benchmark_gpu.py` times CPU, GPU-unbatched (COBYLA), and GPU-batched
(L-BFGS) on one instance and prints the two honest ratios — the launch-bound fix
(GPU-unbatched / GPU-batched) and GPU-vs-CPU:

```bash
python examples/benchmark_gpu.py --prescreen 20 --k 8 --p 3
```

See **`DGX_B200_walkthrough.md`** for a full step-by-step setup and run guide.

---

## Scope & disclaimer

This is a **methodological scaffold** for research reproducibility, not a
clinical or diagnostic tool. Results on synthetic data illustrate solver
behavior; biological conclusions require the real-data pipeline plus the
external validation and novelty-scoring steps described in proposal §5.6.

License: MIT.
