"""GSE1428 re-processed from the CEL files with RMA: what changes? Exploratory sensitivity analysis; not part of either
frozen plan. Reads the files written by examples/rma_gse1428.R.

  1. Where the offset between the age groups arises: probe intensities, MAS5, RMA without and with its normalisation
     step, and the deposited values.
  2. The pre-screen and the relevance-only panel when the pipeline is given the RMA matrix in place of the deposited one
     (same functions, same normalised arm; the deposited matrix must reproduce the frozen pool).
  3. External AUC of those panels in the two microarray cohorts of the audit (GSE9103, GSE28422). Both were examined
     many times during the audit, so these numbers describe sensitivity and confirm nothing.

  python examples/rma_sensitivity_gse1428.py
"""
import glob, gzip, json, os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.data_real import labels_from_metadata, parse_series_matrix

D = os.environ.get("RMA_DIR", "prereg_out/rma"); GEO = os.environ.get("GEO_DIR", "geo_cache")
GM = os.environ.get("GENEMAP", "1") == "1"
SPEC_D = os.environ.get("D", "GSE1428|Older|Young")
SPEC_V = [os.environ.get("S", "GSE9103|Old sedentary|Young sedentary"),
          os.environ.get("L", "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young")]
N_RANDOM, N_BOOT, K, N_POOL = 500, 2000, 8, 24
FROZEN_POOL = ("AIMP2 ATG5 ATP5C1 C1QA CEBPB CHCHD3 COX5A DAAM2 FAM69A FEZ2 H3F3AP4 HMGXB4 HOXB2 MDH2 MRPS33 MYL6B PCDHGA1 "
               "PCNT SLC38A1 SLIT2 SUCLG1 TBC1D1 TMX2 TPI1").split()
FROZEN_REL = "ATP5C1 CHCHD3 FEZ2 HOXB2 MRPS33 SLC38A1 SUCLG1 TBC1D1".split()
if os.environ.get("FROZEN_POOL"):                       # offline tests on synthetic data
    FROZEN_POOL = os.environ["FROZEN_POOL"].split(); FROZEN_REL = os.environ.get("FROZEN_REL", "").split()
OUT = {}


def qnorm(X):                                           # samples x features; each sample to the mean profile
    order = np.argsort(X, axis=1); ref = np.sort(X, axis=1).mean(0); out = np.empty_like(X)
    np.put_along_axis(out, order, np.broadcast_to(ref, X.shape), axis=1)
    return out


def log2_if_linear(X):
    return np.log2(np.clip(X, 1.0, None)) if np.percentile(X, 99) > 50 else X


def welch(X, y):
    a, b = X[y == 1], X[y == 0]
    return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)


def describe(name, M, y):
    """M: samples x features on the log2 scale. Share of features lower in the older group; per-array median."""
    M = M[:, np.isfinite(M).all(0)]
    share = float(100 * np.mean(M[y == 1].mean(0) < M[y == 0].mean(0))); med = np.median(M, axis=1)
    a = audit.auc(y, -med)                               # 1.0 = every older array has a lower median than every young one
    print(f"  {name:<58s} lower in older {share:5.1f}% | array median: older {med[y == 1].mean():6.3f}, young {med[y == 0].mean():6.3f}"
          f" | AUC of a lower median {a:.3f}")
    OUT.setdefault("offset", {})[name] = {"share_lower_in_older": share, "median_older": float(med[y == 1].mean()),
                                         "median_young": float(med[y == 0].mean()), "auc_lower_median": a, "features": int(M.shape[1])}


def r_table(name, sids):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return None, None
    df = pd.read_csv(p, sep="\t", index_col=0)
    miss = [s for s in sids if s not in df.columns]
    if miss:
        sys.exit(f"{name}: {len(miss)} samples of the series matrix are missing, e.g. {miss[:3]}; columns are {list(df.columns[:4])}")
    return df[list(sids)].to_numpy(float).T, [str(i) for i in df.index]


# ------------------------------------------------------------------ 1. where the offset arises
s = audit.parse_cohort_spec(SPEC_D)
src = s["matrix"] or sorted(glob.glob(f"{GEO}/{s['gse']}[-_]*series_matrix.txt.gz"))[0]
Xd, probes_d, sids_all, meta_all = parse_series_matrix(src)
kept, y = labels_from_metadata(sids_all, meta_all, s["case"], s["control"])
sids = [sids_all[i] for i in kept]; Xd = Xd[kept]
print(f"### 1. Offset between the age groups in {s['gse']} ({int(y.sum())} older / {int((y == 0).sum())} young), probe-set level")
Xr, probes_r = r_table("GSE1428_rma.tsv", sids)
if Xr is None:
    sys.exit(f"{D}/GSE1428_rma.tsv not found: run examples/rma_gse1428.R first")
Xn, _ = r_table("GSE1428_rma_no_normalisation.tsv", sids); Xm, probes_m = r_table("GSE1428_mas5.tsv", sids)
okd = np.isfinite(Xd).all(0); Xd, probes_d = Xd[:, okd], [p for p, k in zip(probes_d, okd) if k]
linear = bool(np.percentile(Xd, 99) > 50); Ld = log2_if_linear(Xd)
print(f"  deposited matrix: {len(probes_d)} probe sets, {'linear' if linear else 'log'} scale; RMA: {len(probes_r)} probe sets")
qc = os.path.join(D, "GSE1428_cel_qc.tsv")
if os.path.exists(qc):
    q = pd.read_csv(qc, sep="\t").set_index("sample").loc[sids]
    pm = q["log2_pm_median"].to_numpy(float)
    print(f"  {'CEL files, perfect-match probes (no processing)':<58s} {'':>21s} | array median: older {pm[y == 1].mean():6.3f}, young {pm[y == 0].mean():6.3f}"
          f" | AUC of a lower median {audit.auc(y, -pm):.3f}")
    OUT["cel_pm_median"] = {"older": float(pm[y == 1].mean()), "young": float(pm[y == 0].mean()), "auc_lower_median": audit.auc(y, -pm)}
    dates = q["scan_date"].astype(str).str.extract(r"(\d{2}/\d{2}/\d{2,4}|\d{4}-\d{2}-\d{2})")[0]
    if dates.notna().any():
        tab = pd.crosstab(dates.fillna("not recorded").to_numpy(), np.where(y == 1, "older", "young"), rownames=["scan date"], colnames=[""])
        print("  scan dates (arrays per date and group):"); print("    " + tab.to_string().replace("\n", "\n    "))
        OUT["scan_dates"] = {str(k): {c: int(v) for c, v in r.items()} for k, r in tab.iterrows()}
    else:
        print("  scan dates: not recorded in the CEL files")
if Xn is not None:
    describe("RMA without the normalisation step", Xn, y)
if Xm is not None:
    describe("MAS5 from the CEL files (log2)", np.log2(np.clip(Xm, 1.0, None)), y)
describe("deposited values" + (" (log2)" if linear else ""), Ld, y)
describe("deposited values, log2 + quantile normalisation", qnorm(Ld), y)
describe("RMA", Xr, y)

common = [p for p in probes_d if p in set(probes_r)]
id_d = {p: i for i, p in enumerate(probes_d)}; id_r = {p: i for i, p in enumerate(probes_r)}
A = Ld[:, [id_d[p] for p in common]]; B = Xr[:, [id_r[p] for p in common]]
print(f"\n  agreement on {len(common)} probe sets present in both:")
r_rma = [float(np.corrcoef(A[i], B[i])[0, 1]) for i in range(len(A))]
print(f"    within an array, deposited (log2) against RMA: Pearson r median {np.median(r_rma):.3f} (range {min(r_rma):.3f} to {max(r_rma):.3f})")
if Xm is not None:
    id_m = {p: i for i, p in enumerate(probes_m)}; cm = [p for p in common if p in id_m]
    Am = Ld[:, [id_d[p] for p in cm]]; Bm = np.log2(np.clip(Xm[:, [id_m[p] for p in cm]], 1.0, None))
    r_m = [float(np.corrcoef(Am[i], Bm[i])[0, 1]) for i in range(len(Am))]; dlt = np.median(Am - Bm, axis=1)
    print(f"    within an array, deposited (log2) against MAS5: Pearson r median {np.median(r_m):.3f} (range {min(r_m):.3f} to {max(r_m):.3f});"
          f" median log2 difference per array: older {dlt[y == 1].mean():+.3f}, young {dlt[y == 0].mean():+.3f}")
    OUT["deposited_vs_mas5"] = {"r_median": float(np.median(r_m)), "shift_older": float(dlt[y == 1].mean()), "shift_young": float(dlt[y == 0].mean())}
t_d, t_r = welch(qnorm(A), y), welch(B, y)
rho = float(spearmanr(t_d, t_r)[0]); print(f"    Welch t per probe set, deposited + quantile normalisation against RMA: Spearman {rho:.3f}")
for n in (24, 100, 500):
    a, b = set(np.argsort(-np.abs(t_d))[:n]), set(np.argsort(-np.abs(t_r))[:n])
    print(f"      top {n} by |t|: {len(a & b)} shared")
OUT["probe_level_t_spearman"] = rho; OUT["within_array_r_rma_median"] = float(np.median(r_rma))

# ------------------------------------------------------------------ 2. the pipeline on the RMA matrix
print("\n### 2. Pre-screen and relevance-only panel, pipeline functions, normalised arm")
rma_path = os.path.join(D, "GSE1428_RMA_series_matrix.txt.gz")
opener = gzip.open if src.endswith(".gz") else open
with opener(src, "rt", errors="replace") as fh, gzip.open(rma_path, "wt") as out:
    for ln in fh:
        out.write(ln)
        if ln.startswith("!series_matrix_table_begin"):
            break
    Xall, _ = r_table("GSE1428_rma.tsv", sids_all)
    out.write("\t".join(['"ID_REF"'] + [f'"{x}"' for x in sids_all]) + "\n")
    for j, p in enumerate(probes_r):
        out.write(f'"{p}"\t' + "\t".join(f"{v:.5f}" for v in Xall[:, j]) + "\n")
    out.write("!series_matrix_table_end\n")
spec_rma = "|".join(SPEC_D.split("|")[:3] + [rma_path])


def load(spec, mode):
    os.environ["SQ_NORMALIZE"] = mode
    return audit.load_from_spec(spec, destdir=GEO, gene_map=GM)


dep, rma, rma_plain = load(SPEC_D, "quantile"), load(spec_rma, "quantile"), load(spec_rma, "none")
vals = [load(v, "quantile") for v in SPEC_V]
genes = audit.shared_genes([dep.ds, rma.ds] + [v.ds for v in vals])
print(f"  genes shared by the discovery matrices and the two validation cohorts: {len(genes)}")


def select(co):
    ds = audit.restrict(co.ds, genes)
    d, rel, _, _ = audit.pool_qubo(ds, n_pool=N_POOL, k=K)
    pool = list(d.gene_names); top = sorted(pool[i] for i in np.argsort(rel)[::-1][:K])
    t = welch(ds.X, ds.y); rank = {g: r + 1 for r, g in enumerate(np.array(genes)[np.argsort(-np.abs(t))])}
    return ds, sorted(pool), top, rank, float(100 * np.mean(t < 0))


sel = {"deposited + quantile normalisation": select(dep), "RMA (then the same arm)": select(rma), "RMA, no further normalisation": select(rma_plain)}
anchor_pool = sorted(sel["deposited + quantile normalisation"][1]) == sorted(FROZEN_POOL)
anchor_rel = sel["deposited + quantile normalisation"][2] == sorted(FROZEN_REL)
print(f"  anchor: deposited matrix reproduces the frozen pool: {'yes' if anchor_pool else 'NO'}; the frozen relevance-only panel: {'yes' if anchor_rel else 'NO'}")
if not anchor_pool:
    print("    frozen pool genes not reproduced:", sorted(set(FROZEN_POOL) - set(sel['deposited + quantile normalisation'][1])))
OUT["anchor"] = {"pool": bool(anchor_pool), "relevance_only": bool(anchor_rel)}; OUT["selection"] = {}
for name, (ds, pool, top, rank, share) in sel.items():
    fr = sorted(rank.get(g, len(genes)) for g in FROZEN_POOL if g in rank)
    print(f"  {name}: genes lower in older {share:.1f}%; pool shares {len(set(pool) & set(FROZEN_POOL))} of {N_POOL} genes with the frozen pool;"
          f" relevance-only panel shares {len(set(top) & set(FROZEN_REL))} of {K}")
    print(f"      rank by |t| of the frozen pool genes: median {int(np.median(fr))}, {sum(r <= 100 for r in fr)} within the top 100, {sum(r <= 500 for r in fr)} within the top 500")
    print(f"      pool: {' '.join(pool)}"); print(f"      relevance only: {' '.join(top)}")
    OUT["selection"][name] = {"share_lower_in_older": share, "pool": pool, "relevance_only": top, "pool_shared_with_frozen": len(set(pool) & set(FROZEN_POOL)),
                              "relevance_shared_with_frozen": len(set(top) & set(FROZEN_REL)), "frozen_pool_ranks": fr}

# ------------------------------------------------------------------ 3. external AUC
print("\n### 3. External AUC (classifier trained on the discovery matrix named in the row, applied without refitting)")
rng = np.random.default_rng(0)


def evaluate(train, panel, test):
    te = audit.restrict(test.ds, genes); Ztr, Zte = audit.zscore(train.X), audit.zscore(te.X)
    sc = audit.panel_scores(Ztr, train.y, Zte, audit.gene_index(genes, panel))
    a = audit.auc(te.y, sc); boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(sc), len(sc))
        if 0 < te.y[i].sum() < len(i):
            boot.append(audit.auc(te.y[i], sc[i]))
    return a, np.percentile(boot, [2.5, 97.5])


def random_mean(train, pool, test):
    te = audit.restrict(test.ds, genes); Ztr, Zte = audit.zscore(train.X), audit.zscore(te.X); idx = np.array(audit.gene_index(genes, pool))
    return float(np.mean([audit.auc(te.y, audit.panel_scores(Ztr, train.y, Zte, rng.choice(idx, K, replace=False))) for _ in range(N_RANDOM)]))


OUT["auc"] = {}
rows = [("frozen relevance-only panel, trained on deposited + QN (anchor)", "deposited + quantile normalisation", FROZEN_REL),
        ("frozen relevance-only panel, trained on RMA", "RMA (then the same arm)", FROZEN_REL),
        ("RMA relevance-only panel, trained on RMA", "RMA (then the same arm)", sel["RMA (then the same arm)"][2])]
for label, key, panel in rows:
    if not all(g in genes for g in panel):
        print(f"  {label}: panel genes not all measured"); continue
    line = f"  {label:<66s}"
    for v in vals:
        a, ci = evaluate(sel[key][0], panel, v); line += f" {v.name} {a:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"
        OUT["auc"].setdefault(label, {})[v.name] = {"auc": a, "ci": [float(ci[0]), float(ci[1])]}
    print(line)
for key in ("deposited + quantile normalisation", "RMA (then the same arm)"):
    line = f"  mean of {N_RANDOM} random {K}-gene panels from the pool of: {key:<36s}"
    for v in vals:
        mval = random_mean(sel[key][0], sel[key][1], v); line += f" {v.name} {mval:.3f}"
        OUT["auc"].setdefault("random pool panels | " + key, {})[v.name] = mval
    print(line)
print("  intervals: percentile bootstrap over test arrays; GSE28422 holds two biopsies of most participants, so its interval is too narrow.")
json.dump(OUT, open(os.path.join(D, "rma_sensitivity.json"), "w"), indent=1)
print("\nwritten:", os.path.join(D, "rma_sensitivity.json"))
