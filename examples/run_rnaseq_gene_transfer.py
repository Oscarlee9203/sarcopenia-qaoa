"""Audit 5 -- does each candidate gene, and each pre-specified panel, transfer from the
microarray discovery cohort to RNA-seq (GSE164471 biopsies, GTEx post-mortem)?"""
import glob, json, os, re, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso
from sarcopenia_qaoa.data import ExpressionDataset
from sarcopenia_qaoa.qubo import build_mrmr_qubo

gm = os.environ.get("GENEMAP", "1") == "1"
CONS = os.environ.get("CONS", "HOXB2 FZD1 FZD2 WNT11 GADD45G NDN").split()
KNOWN = {"HOXB2": "ENSG00000173917", "FZD1": "ENSG00000157240", "FZD2": "ENSG00000180340",
         "WNT11": "ENSG00000085741", "GADD45G": "ENSG00000130222", "NDN": "ENSG00000182636"}
K = 8
disc = audit.load_from_spec(os.environ["D"], gene_map=gm)
vals = [audit.load_from_spec(os.environ[k], gene_map=gm) for k in ("S", "L")]
A = audit.restrict(disc.ds, audit.shared_genes([disc.ds] + [v.ds for v in vals]))
cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=24, k=K)
cand = list(cand_ds.gene_names)
Ztr, ytr = audit.zscore(audit.restrict(A, cand).X), A.y
pos = {g: i for i, g in enumerate(cand)}
pick = lambda x: [cand[i] for i in np.where(np.asarray(x) == 1)[0]]
panels = {"HOXB2 alone": ["HOXB2"] if "HOXB2" in pos else [cand[int(np.argmax(rel))]],
          "relevance only (beta = 0)": pick(audit.exact_qubo_minimum(build_mrmr_qubo(rel, red, k=K, beta=0.0))[0]),
          "QUBO optimum (beta = 1)": pick(audit.exact_qubo_minimum(qubo)[0]),
          "consensus panel": [g for g in CONS if g in pos],
          "greedy mRMR": pick(solve_greedy_mrmr(rel, red, K)),
          "LASSO": pick(solve_lasso(cand_ds.X, cand_ds.y, K))}

def load_gse164471(path):
    df = pd.read_csv(path, sep=None, engine="python")
    rx = re.compile(r"AGE[ _]?(\d+)", re.I)
    samp = [c for c in df.columns if rx.search(str(c))]
    other = [c for c in df.columns if c not in samp]
    print(f"  {os.path.basename(path)}: {df.shape[0]} rows, {len(samp)} sample columns; other columns: {other[:8]}")
    if not samp:
        print("  no sample columns with AGE<number> in the name; first columns:", list(df.columns[:12])); return None
    age = np.array([int(rx.search(str(c)).group(1)) for c in samp])
    sym = None
    for c in other:
        v = df[c].astype(str)
        if v.isin(cand).sum() >= len(cand) // 2:
            sym = v; print(f"  gene symbols taken from column {c!r}"); break
    if sym is None:
        idc = next((c for c in other if df[c].astype(str).str.startswith("ENSG").mean() > 0.5), other[0] if other else None)
        ids = (df[idc] if idc is not None else pd.Series(df.index)).astype(str).str.replace(r"\.\d+$", "", regex=True)
        have, m = set(ids), {}
        try:
            import requests
            for g in cand:
                r = requests.get(f"https://rest.ensembl.org/xrefs/symbol/homo_sapiens/{g}",
                                 params={"content-type": "application/json", "object_type": "gene"}, timeout=20)
                hit = [d["id"] for d in r.json() if d.get("id", "").startswith("ENSG") and d["id"] in have] if r.ok else []
                if hit: m[hit[0]] = g
            bad = [g for g, e in KNOWN.items() if g in pos and m.get(e, g) != g]
            print(f"  Ensembl look-up mapped {len(m)}/{len(cand)} pool genes" + (f"; DISAGREES with known IDs for {bad}" if bad else ""))
        except Exception as e:
            print(f"  Ensembl look-up unavailable ({type(e).__name__}); using the six verified IDs only")
        for g, e in KNOWN.items():
            if e in have: m[e] = g
        sym = ids.map(m)
    keep = sym.isin(cand).to_numpy()
    counts = df[samp].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
    X = np.log2(counts / counts.sum(0, keepdims=True) * 1e6 + 1.0)[keep].T
    names = list(sym[keep])
    first = [names.index(g) for g in dict.fromkeys(names)]
    return X[:, first], [names[i] for i in first], age

def report(name, X, genes, y, extra=None):
    gi = {g: i for i, g in enumerate(genes)}
    Zt = audit.zscore(X)
    print(f"\n=== {name}: {len(y)} samples ({int(y.sum())} aged / {int((y == 0).sum())} young); "
          f"{len(genes)}/{len(cand)} pool genes measured ===")
    print("  pre-specified panels trained on the microarray discovery cohort, applied without refitting:")
    for pn, pg in panels.items():
        use = [g for g in pg if g in gi]
        if not use: print(f"    {pn:<28s} not measured"); continue
        s = audit.panel_scores(Ztr[:, [pos[g] for g in use]], ytr, Zt[:, [gi[g] for g in use]], list(range(len(use))))
        a, lo, hi = audit.sample_bootstrap_auc(y, s, 2000, 0)
        print(f"    {pn:<28s} {len(use)}/{len(pg)} genes  AUC {a:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print("  single genes (direction fixed by the discovery cohort; below 0.5 = reversed):")
    rows = []
    for g in cand:
        if g not in gi: rows.append((g, np.nan, np.nan, np.nan, np.nan)); continue
        s = audit.panel_scores(Ztr[:, [pos[g]]], ytr, Zt[:, [gi[g]]], [0])
        a, lo, hi = audit.sample_bootstrap_auc(y, s, 1000, 0)
        rows.append((g, a, lo, hi, extra[g] if extra and g in extra else np.nan))
    for g, a, lo, hi, r in sorted(rows, key=lambda t: -np.nan_to_num(t[1], nan=-1)):
        if np.isnan(a): print(f"    {g:<10s} not measured"); continue
        print(f"    {g:<10s} AUC {a:.2f} [{lo:.2f}, {hi:.2f}]" + (f"   Spearman with age (all ages) {r:+.2f}" if not np.isnan(r) else ""))
    return {g: a for g, a, *_ in rows}

res = {}
p = sorted(glob.glob("geo_cache/*164471*"))
print("\nGSE164471 file:", p)
if p:
    got = load_gse164471(p[0])
    if got:
        X, genes, age = got
        rho = {g: float(spearmanr(X[:, i], age)[0]) for i, g in enumerate(genes)}
        m = (age >= 60) | (age <= 40)
        print(f"  ages {age.min()}-{age.max()} ({len(age)} samples); aged >= 60, young <= 40")
        res["GSE164471"] = report("GSE164471 (RNA-seq, biopsies)", X[m], genes, (age[m] >= 60).astype(int), rho)
print("\nGTEx folder:", sorted(os.listdir("gtex")) if os.path.isdir("gtex") else "missing")
g1, g2, g3 = (sorted(glob.glob(f"gtex/*{k}*")) for k in ("gct", "SampleAttributes", "SubjectPhenotypes"))
if g1 and g2 and g3:
    from sarcopenia_qaoa.data_real import load_gtex_muscle
    V = load_gtex_muscle(g1[0], g2[0], subject_phenotypes_path=g3[0])
    gi = {g: i for i, g in enumerate(V.gene_names)}
    use = [g for g in cand if g in gi]
    res["GTEx"] = report("GTEx skeletal muscle (RNA-seq, post-mortem)", audit._impute_cols(V.X[:, [gi[g] for g in use]]), use, V.y)
else:
    print("  GTEx files not all found (need *gct*, *SampleAttributes*, *SubjectPhenotypes* in ./gtex)")
json.dump(res, open(os.path.join(os.environ.get("OUT", "audit_out"), "rnaseq_gene_transfer.json"), "w"), indent=1)
