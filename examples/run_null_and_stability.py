"""Audit 8 -- is the selected panel better than chance, and how much of the result
depends on which discovery samples happened to be in the cohort?
  1. random-panel nulls: genes drawn from the whole genome, and from the 24-gene pool
  2. discovery subsampling: drop two samples per class, redo the selection, re-score
Run with SQ_NORMALIZE=quantile so that every cohort is normalised per sample."""
import glob, os, re, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso
from sarcopenia_qaoa.data import ExpressionDataset
from sarcopenia_qaoa.qubo import build_mrmr_qubo

gm = os.environ.get("GENEMAP", "1") == "1"
K, NPOOL = 8, 24
NNULL = int(os.environ.get("NNULL", "2000"))
NSUB = int(os.environ.get("NSUB", "200"))
print(f"per-sample normalisation: {os.environ.get('SQ_NORMALIZE', 'none (as deposited)')}")
disc = audit.load_from_spec(os.environ["D"], gene_map=gm)
vals = [audit.load_from_spec(os.environ[k], gene_map=gm) for k in ("S", "L")]
A = audit.restrict(disc.ds, audit.shared_genes([disc.ds] + [v.ds for v in vals]))
clean = lambda X: audit._impute_cols(np.asarray(X, float))

# ---- test cohorts as (name, {gene: column}, samples x genes matrix, y) ----
tests = [(v.name, {g: i for i, g in enumerate(v.ds.gene_names)}, clean(v.ds.X), v.ds.y) for v in vals]
p = sorted(glob.glob("geo_cache/*164471*"))
if p:
    df = pd.read_csv(p[0], sep=None, engine="python")
    rx = re.compile(r"AGE[ _]?(\d+)", re.I)
    samp = [c for c in df.columns if rx.search(str(c))]
    symc = next((c for c in df.columns if "gene name" in str(c).lower() or str(c).lower() in ("gene_name", "symbol")), None)
    if samp and symc is not None:
        age = np.array([int(rx.search(str(c)).group(1)) for c in samp])
        C = df[samp].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
        m = (age >= 60) | (age <= 40)
        L2 = np.log2(C / C.sum(0, keepdims=True) * 1e6 + 1.0)[:, m].T
        tot, best = C.sum(1), {}
        for i, g in enumerate(df[symc].astype(str)):
            if g not in best or tot[i] > tot[best[g]]: best[g] = i
        tests.append(("GSE164471", best, L2, (age[m] >= 60).astype(int)))
g1, g2, g3 = (sorted(glob.glob(f"gtex/*{k}*")) for k in ("gct", "SampleAttributes", "SubjectPhenotypes"))
if g1 and g2 and g3:
    from sarcopenia_qaoa.data_real import load_gtex_muscle
    V = load_gtex_muscle(g1[0], g2[0], subject_phenotypes_path=g3[0])
    tests.append(("GTEx", {g: i for i, g in enumerate(V.gene_names)}, clean(V.X), V.y))
names = [t[0] for t in tests]

# ---- universe: genes measured, with non-zero variance, in every cohort ----
U = [g for g in A.gene_names if all(g in t[1] for t in tests)]
ZT = [X[:, [col[g] for g in U]] for name, col, X, y in tests]
ai = {g: i for i, g in enumerate(A.gene_names)}
XA = A.X[:, [ai[g] for g in U]]
ok = np.all([z.std(0) > 0 for z in ZT], axis=0) & (XA.std(0) > 0)
U = [g for g, k in zip(U, ok) if k]
XA = XA[:, ok]; ZT = [audit.zscore(z[:, ok]) for z in ZT]
ui = {g: i for i, g in enumerate(U)}
Ztr, ytr = audit.zscore(XA), A.y
print(f"\nuniverse: {len(U)} genes measured in all {len(tests)} test cohorts (of {len(A.gene_names)} used for pre-screening)")

cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=NPOOL, k=K)
cand = list(cand_ds.gene_names)
pick = lambda x: [cand[i] for i in np.where(np.asarray(x) == 1)[0]]
panels = {"relevance only (beta = 0)": pick(audit.exact_qubo_minimum(build_mrmr_qubo(rel, red, k=K, beta=0.0))[0]),
          "QUBO optimum (beta = 1)": pick(audit.exact_qubo_minimum(qubo)[0]),
          "greedy mRMR": pick(solve_greedy_mrmr(rel, red, K)),
          "LASSO": pick(solve_lasso(cand_ds.X, cand_ds.y, K))}
missing = [g for g in cand if g not in ui]
print(f"pool: {', '.join(cand)}" + (f"\n  pool genes outside the universe (skipped in the nulls): {missing}" if missing else ""))

def panel_auc(genes, Ztrain=None, ytrain=None):
    use = [g for g in genes if g in ui]
    idx = [ui[g] for g in use]
    Zt = Ztr if Ztrain is None else Ztrain
    s_by = []
    for (name, col, X, y), Z in zip(tests, ZT):
        s = audit.panel_scores(Zt[:, idx], ytr if ytrain is None else ytrain, Z[:, idx], list(range(len(idx))))
        s_by.append(audit.auc(y, s))
    return np.array(s_by)

def null_auc(source_idx, size, n, seed):
    rng = np.random.default_rng(seed)
    combos = np.array([rng.choice(source_idx, size, replace=False) for _ in range(n)])
    out = np.empty((n, len(tests)))
    for s in range(0, n, 500):
        c = combos[s:s + 500]
        W, _ = audit.batched_logreg(Ztr, ytr, c)
        for j, ((name, col, X, y), Z) in enumerate(zip(tests, ZT)):
            out[s:s + 500, j] = audit.batched_auc(audit.batched_scores(Z, c, W), y)
    return out

print(f"\n=== 1. random-panel nulls ({NNULL} draws each; trained on the discovery cohort, applied unchanged) ===")
allU, poolU = np.arange(len(U)), np.array([ui[g] for g in cand if g in ui])
nulls = {}
for size in sorted({len(v) for v in panels.values()} | {K}):
    nulls[size] = (null_auc(allU, size, NNULL, 0), null_auc(poolU, size, NNULL, 1))
    for label, M in zip(("genome-wide", "from the pool"), nulls[size]):
        print(f"  {size} random genes, {label:<14s}" + "".join(
            f"  {n}: mean {M[:, j].mean():.3f} (5-95% {np.percentile(M[:, j], 5):.3f}-{np.percentile(M[:, j], 95):.3f})" for j, n in enumerate(names)))
print("  selected panels: AUC, then the percentage of genome-wide / pool random panels of the same size that score at or below it")
for pn, pg in panels.items():
    a = panel_auc(pg)
    G, P = nulls[len(pg)]
    print(f"  {pn:<28s}" + "".join(f"  {n}: {a[j]:.3f} ({100 * np.mean(G[:, j] <= a[j]):.0f} / {100 * np.mean(P[:, j] <= a[j]):.0f})" for j, n in enumerate(names)))

print(f"\n=== 2. discovery subsampling ({NSUB} draws; two samples per class left out, selection and classifier redone each time) ===")
from sarcopenia_qaoa.preprocess import prescreen_features, preprocess
rng = np.random.default_rng(0)
n1, n0 = int(A.y.sum()), int((A.y == 0).sum())
freq, sel = {}, {m: {} for m in ("relevance top-8", "QUBO optimum", "greedy mRMR")}
res = {m: [] for m in sel}
jac, t0 = [], time.time()
for b in range(NSUB):
    idx = np.sort(audit.stratified_subsample(A.y, n1 - 2, n0 - 2, rng))
    sub = ExpressionDataset(X=A.X[idx], y=A.y[idx], gene_names=list(A.gene_names))
    cds, r, R, q = audit.pool_qubo(sub, n_pool=NPOOL, k=K)
    cg = list(cds.gene_names)
    for g in cg: freq[g] = freq.get(g, 0) + 1
    jac.append(len(set(cg) & set(cand)) / len(set(cg) | set(cand)))
    chosen = {"relevance top-8": [cg[i] for i in np.argsort(-np.asarray(r))[:K]],
              "QUBO optimum": [cg[i] for i in np.where(audit.exact_qubo_minimum(q)[0] == 1)[0]],
              "greedy mRMR": [cg[i] for i in np.where(np.asarray(solve_greedy_mrmr(r, R, K)) == 1)[0]]}
    Zs = audit.zscore(XA[idx])
    for mname, genes in chosen.items():
        for g in genes: sel[mname][g] = sel[mname].get(g, 0) + 1
        res[mname].append(panel_auc(genes, Zs, A.y[idx]))
    if b == 9: print(f"  (10 draws in {time.time() - t0:.0f} s; about {(time.time() - t0) * NSUB / 10 / 60:.1f} min in total)", flush=True)
print(f"  pool overlap with the full-cohort pool: mean Jaccard {np.mean(jac):.2f}; mean genes shared {np.mean([2 * NPOOL * j / (1 + j) for j in jac]):.1f} of {NPOOL}")
top = sorted(freq.items(), key=lambda kv: -kv[1])
print("  genes entering the pool most often: " + ", ".join(f"{g} {100 * c / NSUB:.0f}%" for g, c in top[:30]))
print("  full-cohort pool genes, how often they stay in the pool: " + ", ".join(f"{g} {100 * freq.get(g, 0) / NSUB:.0f}%" for g in cand))
for mname in sel:
    M = np.array(res[mname])
    print(f"  {mname:<16s}" + "".join(f"  {n}: mean {M[:, j].mean():.3f}, SD {M[:, j].std(ddof=1):.3f} (5-95% {np.percentile(M[:, j], 5):.3f}-{np.percentile(M[:, j], 95):.3f})" for j, n in enumerate(names)))
    print(f"  {'':<16s}  most selected: " + ", ".join(f"{g} {100 * c / NSUB:.0f}%" for g, c in sorted(sel[mname].items(), key=lambda kv: -kv[1])[:10]))
