"""Audit 6 -- direction, measurability and a paired comparison for the candidate pool.
  1. which genes each pre-specified panel contains
  2. direction of change in the discovery cohort (is the pool one-sided?)
  3. how strongly each pool gene is expressed on every platform
  4. paired bootstrap of the AUC difference, relevance-only minus QUBO optimum"""
import glob, os, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr
from sarcopenia_qaoa.qubo import build_mrmr_qubo

gm = os.environ.get("GENEMAP", "1") == "1"
RX = os.environ.get("RX")
K = 8
disc = audit.load_from_spec(os.environ["D"], gene_map=gm)
vals = [audit.load_from_spec(os.environ[k], gene_map=gm) for k in ("S", "L")]
A = audit.restrict(disc.ds, audit.shared_genes([disc.ds] + [v.ds for v in vals]))
cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=24, k=K)
cand = list(cand_ds.gene_names)
pos = {g: i for i, g in enumerate(cand)}
Ztr, ytr = audit.zscore(audit.restrict(A, cand).X), A.y
pick = lambda x: [cand[i] for i in np.where(np.asarray(x) == 1)[0]]
panels = {"relevance only (beta = 0)": pick(audit.exact_qubo_minimum(build_mrmr_qubo(rel, red, k=K, beta=0.0))[0]),
          "QUBO optimum (beta = 1)": pick(audit.exact_qubo_minimum(qubo)[0]),
          "greedy mRMR": pick(solve_greedy_mrmr(rel, red, K))}
print("\n=== 1. panel members ===")
for pn, pg in panels.items():
    print(f"  {pn:<28s} {', '.join(pg)}")

print("\n=== 2. direction of change in the discovery cohort (aged minus young) ===")
XA = audit._impute_cols(np.asarray(A.X, float))
a, b = XA[A.y == 1], XA[A.y == 0]
t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)
tg = dict(zip(A.gene_names, t))
order = np.argsort(-np.abs(t))
for n in sorted({min(n, len(t)) for n in (24, 100, 500, 2000, len(t))}):
    print(f"  top {n:>6d} genes by |t|: {100 * np.mean(t[order[:n]] < 0):5.1f}% lower in aged")
print(f"  pool: {sum(tg[g] < 0 for g in cand)}/{len(cand)} lower in aged")

def pct_table(ds):
    X = audit._impute_cols(np.asarray(ds.X, float))
    med = np.median(X, 0)
    return {g: 100.0 * np.mean(med < med[i]) for i, g in enumerate(ds.gene_names) if g in pos}

def load_counts(path):
    df = pd.read_csv(path, sep=None, engine="python")
    rx = re.compile(r"AGE[ _]?(\d+)", re.I)
    samp = [c for c in df.columns if rx.search(str(c))]
    symc = next((c for c in df.columns if c not in samp and df[c].astype(str).isin(cand).sum() >= len(cand) // 2), None)
    if not samp or symc is None:
        print("  could not read the GSE164471 file (no AGE columns or no gene-name column)"); return None
    age = np.array([int(rx.search(str(c)).group(1)) for c in samp])
    C = df[samp].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    cpm = C / C.sum(0, keepdims=True) * 1e6
    sym = df[symc].astype(str).to_numpy()
    rows = {}
    for g in cand:
        r = np.where(sym == g)[0]
        if len(r): rows[g] = (int(r[np.argmax(C[r].sum(1))]), len(r))
    return C, cpm, age, rows

rna = {}
p = sorted(glob.glob("geo_cache/*164471*"))
got = load_counts(p[0]) if p else None
if got:
    C, cpm, age, rows = got
    medall = np.median(cpm, 1)
    for g, (r, nrow) in rows.items():
        rna[g] = (np.median(cpm[r]), 100 * np.mean(C[r] == 0), 100 * np.mean(medall < medall[r]), nrow)
gt, V = {}, None
g1, g2, g3 = (sorted(glob.glob(f"gtex/*{k}*")) for k in ("gct", "SampleAttributes", "SubjectPhenotypes"))
if g1 and g2 and g3:
    from sarcopenia_qaoa.data_real import load_gtex_muscle
    V = load_gtex_muscle(g1[0], g2[0], subject_phenotypes_path=g3[0])
    gi = {g: i for i, g in enumerate(V.gene_names)}
    VX = audit._impute_cols(np.asarray(V.X, float))
    medv = np.median(VX, 0)
    for g in cand:
        if g in gi: gt[g] = (2 ** medv[gi[g]] - 1, 100 * np.mean(medv < medv[gi[g]]))

print("\n=== 3. expression level of each pool gene ===")
print("  pct = percentile of the gene's median among all genes measured in that cohort (low = near background)")
pd_, ps, pl = pct_table(disc.ds), pct_table(vals[0].ds), pct_table(vals[1].ds)
print(f"  {'gene':<10s}{'discovery':>12s}{'t':>7s}{'pct ' + disc.name:>14s}{'pct ' + vals[0].name:>14s}{'pct ' + vals[1].name:>14s}"
      f"{'CPM':>9s}{'zero %':>8s}{'pct RNA':>9s}{'GTEx TPM':>10s}{'pct GTEx':>10s}")
for g in sorted(cand, key=lambda g: tg[g]):
    r, x = rna.get(g), gt.get(g)
    print(f"  {g:<10s}{'lower' if tg[g] < 0 else 'HIGHER':>12s}{tg[g]:>7.1f}{pd_.get(g, np.nan):>14.0f}{ps.get(g, np.nan):>14.0f}{pl.get(g, np.nan):>14.0f}"
          + (f"{r[0]:>9.2f}{r[1]:>8.0f}{r[2]:>9.0f}" if r else f"{'--':>9s}{'--':>8s}{'--':>9s}")
          + (f"{x[0]:>10.2f}{x[1]:>10.0f}" if x else f"{'--':>10s}{'--':>10s}"))
dup = {g: n for g, (_, _, _, n) in rna.items() if n > 1}
if dup: print(f"  genes with more than one row in the GSE164471 file (row with most reads used): {dup}")

print("\n=== 4. paired bootstrap of the AUC difference (same resamples for both panels) ===")
def paired(y, sa, sb, groups, n_boot=4000, seed=0):
    uniq = np.unique(groups); mem = [np.where(groups == u)[0] for u in uniq]
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) == 2: d.append(audit.auc(y[idx], sa[idx]) - audit.auc(y[idx], sb[idx]))
    d = np.array(d)
    return audit.auc(y, sa) - audit.auc(y, sb), np.percentile(d, 2.5), np.percentile(d, 97.5), np.mean(d > 0)

def scores(Zt, gi_, genes):
    use = [g for g in genes if g in gi_]
    return audit.panel_scores(Ztr[:, [pos[g] for g in use]], ytr, Zt[:, [gi_[g] for g in use]], list(range(len(use))))

tests = []
for v, tag in zip(vals, ("post hoc", "post hoc")):
    ds = audit.restrict(v.ds, cand)
    grp = np.arange(len(ds.y))
    if RX and v is vals[1]:
        ids, how = audit.resolve_participants(v, subject_regex=RX, verbose=False)
        if ids is not None: grp, tag = np.asarray(ids), "post hoc; participants resampled"
    tests.append((v.name, tag, audit.zscore(ds.X), {g: i for i, g in enumerate(ds.gene_names)}, ds.y, grp))
if got:
    m = (age >= 60) | (age <= 40)
    gs = [g for g in cand if g in rows]
    X = np.log2(cpm[[rows[g][0] for g in gs]] + 1.0).T[m]
    tests.append(("GSE164471", "pre-specified", audit.zscore(X), {g: i for i, g in enumerate(gs)}, (age[m] >= 60).astype(int), np.arange(int(m.sum()))))
if V is not None:
    gs = [g for g in cand if g in gi]
    tests.append(("GTEx", "pre-specified", audit.zscore(VX[:, [gi[g] for g in gs]]), {g: i for i, g in enumerate(gs)}, V.y, np.arange(len(V.y))))
for a_, b_, pre in (("relevance only (beta = 0)", "QUBO optimum (beta = 1)", True), ("relevance only (beta = 0)", "greedy mRMR", False)):
    print(f"  {a_}  minus  {b_}" + ("" if pre else "   (exploratory in every cohort)"))
    for name, tag, Zt, gi_, y, grp in tests:
        tag = tag if pre else tag.replace("pre-specified", "exploratory").replace("post hoc", "exploratory")
        d, lo, hi, fr = paired(np.asarray(y), scores(Zt, gi_, panels[a_]), scores(Zt, gi_, panels[b_]), grp)
        print(f"    {name:<10s} n = {len(y):<4d} difference {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  positive in {100 * fr:.0f}% of resamples  ({tag})")
