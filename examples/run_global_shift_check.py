"""Audit 7 -- is there a sample-level global offset between age groups, and what
survives once every array is normalised per sample?
  1. overall intensity by age group in every cohort, as deposited
  2. the whole analysis repeated in three arms: as deposited / log2 / log2 + quantile-normalised"""
import glob, os, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso
from sarcopenia_qaoa.data import ExpressionDataset
from sarcopenia_qaoa.qubo import build_mrmr_qubo

gm = os.environ.get("GENEMAP", "1") == "1"
RX = os.environ.get("RX")
K = 8
CONS = os.environ.get("CONS", "HOXB2 FZD1 FZD2 WNT11 GADD45G NDN").split()
disc = audit.load_from_spec(os.environ["D"], gene_map=gm)
vals = [audit.load_from_spec(os.environ[k], gene_map=gm) for k in ("S", "L")]

def clean(X): return audit._impute_cols(np.asarray(X, float))
def is_linear(X): return np.percentile(X, 99) > 50
def qnorm(X):
    order = np.argsort(X, axis=1)
    ref = np.sort(X, axis=1).mean(0)
    out = np.empty_like(X)
    np.put_along_axis(out, order, np.broadcast_to(ref, X.shape), axis=1)
    return out
def arm_X(X, arm):
    X = clean(X)
    if arm == "as deposited": return X
    Xl = np.log2(np.clip(X, 1.0, None)) if is_linear(X) else X
    return Xl if arm == "log2" else qnorm(Xl)
def tstat(X, y):
    a, b = X[y == 1], X[y == 0]
    return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)

# ---- RNA-seq cohorts (library-size normalised; identical in every arm) ----
rna = None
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
        L2 = np.log2(C / C.sum(0, keepdims=True) * 1e6 + 1.0)[:, m]
        tot = C.sum(1)
        best = {}
        for i, g in enumerate(df[symc].astype(str)):
            if g not in best or tot[i] > tot[best[g]]: best[g] = i
        rna = (L2, best, (age[m] >= 60).astype(int))
    else:
        print("  GSE164471 file not readable (columns:", list(df.columns[:6]), ")")
gtex = None
g1, g2, g3 = (sorted(glob.glob(f"gtex/*{k}*")) for k in ("gct", "SampleAttributes", "SubjectPhenotypes"))
if g1 and g2 and g3:
    from sarcopenia_qaoa.data_real import load_gtex_muscle
    V = load_gtex_muscle(g1[0], g2[0], subject_phenotypes_path=g3[0])
    gtex = (clean(V.X), {g: i for i, g in enumerate(V.gene_names)}, V.y)

print("\n=== 1. overall intensity by age group, as deposited ===")
print("  'AUC of overall level' = how well age is predicted by nothing but each sample's average over ALL genes")
print("  (0.5 = no global offset; near 1 = aged samples are lower across the board; near 0 = higher across the board)")
def overall(name, X, y, note=""):
    Xl = np.log2(np.clip(X, 1.0, None)) if is_linear(X) else X
    med = np.median(Xl, 1)
    t = tstat(Xl, y)
    print(f"  {name:<10s} n = {len(y):<4d} genes {X.shape[1]:>6d}  lower in aged {100 * np.mean(t < 0):5.1f}%   "
          f"per-sample median (log2): aged {med[y == 1].mean():.3f}, young {med[y == 0].mean():.3f}   "
          f"AUC of overall level {audit.auc(y, -audit.zscore(Xl).mean(1)):.3f}   AUC of median {audit.auc(y, -med):.3f}  {note}")
for c in [disc] + vals:
    X = clean(c.ds.X)
    overall(c.name, X, c.ds.y, "(values look linear)" if is_linear(X) else "(values look log-scale)")
if rna:
    keep = np.median(rna[0], 1) >= 1.0
    overall("GSE164471", rna[0][keep].T, rna[2], "(log2 CPM, genes with median CPM >= 1)")
if gtex:
    keep = np.median(gtex[0], 0) >= 1.0
    overall("GTEx", gtex[0][:, keep], gtex[2], "(log2 TPM, genes with median TPM >= 1)")

def paired(y, sa, sb, groups, n_boot=4000, seed=0):
    uniq = np.unique(groups); mem = [np.where(groups == u)[0] for u in uniq]
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) == 2: d.append(audit.auc(y[idx], sa[idx]) - audit.auc(y[idx], sb[idx]))
    return audit.auc(y, sa) - audit.auc(y, sb), np.percentile(d, 2.5), np.percentile(d, 97.5)

grpL = None
if RX:
    ids, _ = audit.resolve_participants(vals[1], subject_regex=RX, verbose=False)
    grpL = None if ids is None else np.asarray(ids)
pools = {}
for arm in ("as deposited", "log2", "log2 + quantile"):
    print(f"\n=== 2. arm: {arm} ===")
    mk = lambda c: ExpressionDataset(X=arm_X(c.ds.X, arm), y=c.ds.y.copy(), gene_names=list(c.ds.gene_names))
    dA, vA = mk(disc), [mk(v) for v in vals]
    A = audit.restrict(dA, audit.shared_genes([dA] + vA))
    ai = {g: i for i, g in enumerate(A.gene_names)}
    t = tstat(A.X, A.y); order = np.argsort(-np.abs(t))
    print("  discovery, share lower in aged among the top genes by |t|: "
          + ", ".join(f"top {n}: {100 * np.mean(t[order[:n]] < 0):.0f}%" for n in sorted({min(n, len(t)) for n in (24, 100, 500, 2000, len(t))})))
    cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=24, k=K)
    cand = list(cand_ds.gene_names); pools[arm] = cand
    pick = lambda x: [cand[i] for i in np.where(np.asarray(x) == 1)[0]]
    iu = np.triu_indices(len(cand), 1)
    print(f"  pool: {sum(t[ai[g]] < 0 for g in cand)}/{len(cand)} lower in aged; mean pairwise |r| {np.asarray(red)[iu].mean():.2f}; "
          f"{len(set(cand) & set(pools['as deposited']))}/24 shared with the as-deposited pool")
    print(f"  pool genes: {', '.join(cand)}")
    panels = {"HOXB2 alone": ["HOXB2"], "consensus panel (August)": CONS,
              "relevance only (beta = 0)": pick(audit.exact_qubo_minimum(build_mrmr_qubo(rel, red, k=K, beta=0.0))[0]),
              "QUBO optimum (beta = 1)": pick(audit.exact_qubo_minimum(qubo)[0]),
              "greedy mRMR": pick(solve_greedy_mrmr(rel, red, K)),
              "LASSO": pick(solve_lasso(cand_ds.X, cand_ds.y, K))}
    tests = []
    for v, c, grp in zip(vA, vals, (None, grpL)):
        vi = {g: i for i, g in enumerate(v.gene_names)}
        tests.append((c.name, (lambda gs, v=v, vi=vi: v.X[:, [vi[g] for g in gs]]), vi, v.y, np.arange(len(v.y)) if grp is None else grp))
    if rna: tests.append(("GSE164471", (lambda gs: rna[0][[rna[1][g] for g in gs]].T), rna[1], rna[2], np.arange(len(rna[2]))))
    if gtex: tests.append(("GTEx", (lambda gs: gtex[0][:, [gtex[1][g] for g in gs]]), gtex[1], gtex[2], np.arange(len(gtex[2]))))
    def score(genes, get, have):
        use = [g for g in genes if g in ai and g in have]
        if not use: return None
        return audit.panel_scores(audit.zscore(A.X[:, [ai[g] for g in use]]), A.y, audit.zscore(get(use)), list(range(len(use))))
    print(f"  {'external AUC':<28s}" + "".join(f"{n:>11s}" for n, *_ in tests) + "   genes")
    for pn, pg in panels.items():
        row = ""
        for n, get, have, y, grp in tests:
            s = score(pg, get, have)
            row += f"{'--':>11s}" if s is None else f"{audit.auc(y, s):>11.3f}"
        print(f"  {pn:<28s}{row}   {', '.join(pg)}")
    print("  paired difference, relevance only minus QUBO optimum (95% CI):")
    for n, get, have, y, grp in tests:
        sa, sb = score(panels["relevance only (beta = 0)"], get, have), score(panels["QUBO optimum (beta = 1)"], get, have)
        if sa is None or sb is None: continue
        d, lo, hi = paired(np.asarray(y), sa, sb, grp)
        print(f"    {n:<10s} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
