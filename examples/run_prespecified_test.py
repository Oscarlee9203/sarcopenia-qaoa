"""Pre-specified confirmatory test of the corrected muscle-ageing audit (analysis plan v1.1).

Three modes, chosen by environment variables:

  LABELS_ONLY=1              read sample annotation only; print the label map of every
                             new cohort and how many pool genes each platform measures.
                             No expression value is analysed.
  (default)  PRETEST         run the whole analysis with the age labels of every new
                             cohort SHUFFLED (fixed seed). Tests the software; the
                             numbers carry no information about the hypotheses.
  RUN_FOR_REAL=prereg-v1     the single confirmatory run. Requires a clean work tree,
                             HEAD tagged prereg-v1 and no earlier result file.

Everything that the plan freezes is written out below as constants. Do not edit this
file after the tag has been set.
"""
import datetime, gzip, hashlib, json, os, re, subprocess, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
from scipy.stats import rankdata, spearmanr
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso
from sarcopenia_qaoa.data_real import (collapse_probes_to_genes, load_gpl_probe2gene,
                                       parse_series_matrix, series_platform_id)
from sarcopenia_qaoa.qubo import build_mrmr_qubo

# ============================ frozen objects (plan, Section 2) ============================
PLAN_VERSION = "1.3"
TAG = "prereg-v1"
POOL = ("AIMP2 ATG5 ATP5C1 C1QA CEBPB CHCHD3 COX5A DAAM2 FAM69A FEZ2 H3F3AP4 HMGXB4 HOXB2 MDH2 "
        "MRPS33 MYL6B PCDHGA1 PCNT SLC38A1 SLIT2 SUCLG1 TBC1D1 TMX2 TPI1").split()
PANELS = {
    "relevance only": "ATP5C1 CHCHD3 FEZ2 HOXB2 MRPS33 SLC38A1 SUCLG1 TBC1D1".split(),
    "QUBO optimum":   "ATG5 FAM69A FEZ2 H3F3AP4 HOXB2 TBC1D1".split(),
    "greedy mRMR":    "ATP5C1 CHCHD3 FAM69A FEZ2 HOXB2 SLC38A1 SUCLG1 TBC1D1".split(),
    "LASSO":          "ATP5C1 CHCHD3 DAAM2 FAM69A FEZ2 H3F3AP4 HOXB2 SUCLG1".split(),
}
PRIMARY = "relevance only"
K, NPOOL = 8, 24
N_BOOT, N_PERM, N_NULL = 2000, 10000, 2000
SEED_GENOME, SEED_POOL, SEED_BOOT, SEED_PERM, SEED_SHUFFLE = 0, 1, 0, 0, 20261202
ALPHA_H1 = 0.025                      # one-sided, Bonferroni over two primary cohorts
H2_MIN_GAP = 0.10
H3_BAND = (5.0, 95.0)
H5_BAND = (35.0, 65.0)
YOUNG_MAX, OLD_MIN = 40, 65           # dichotomy used where age is continuous
MIN_PER_GROUP = 8
FILES = {"GSE8479": "GSE8479_series_matrix.txt.gz",
         "GSE362": "GSE362-GPL96_series_matrix.txt.gz",
         "GSE674": "GSE674-GPL96_series_matrix.txt.gz",
         "GSE25941": "GSE25941_series_matrix.txt.gz",
         "GSE5086": "GSE5086_series_matrix.txt.gz"}
# sample counts fixed from the annotation on 2 December 2026; the run stops if they differ
EXPECT = {"GSE8479": {"young": 26, "old": 25, "excluded": 14},
          "GSE362": {"young": 7, "old": 8, "excluded": 0},
          "GSE674": {"young": 7, "old": 8, "excluded": 0},
          "GSE25941": {"young": 15, "old": 21, "excluded": 0},
          "GSE5086": {"n": 81, "old": 26, "young": 21, "rectus": 62, "rectus_old": 21, "rectus_young": 13}}

# ================================== run mode ==================================
LABELS_ONLY = os.environ.get("LABELS_ONLY", "0") == "1"
REAL = os.environ.get("RUN_FOR_REAL", "") == TAG
PRETEST = not REAL and not LABELS_ONLY
MODE = "LABELS_ONLY" if LABELS_ONLY else ("CONFIRMATORY" if REAL else "PRETEST")
if os.environ.get("RUN_FOR_REAL") and not REAL:
    sys.exit(f"RUN_FOR_REAL must be exactly '{TAG}' for the confirmatory run.")
# the three switches below exist for the synthetic unit fixtures only
GENEMAP = os.environ.get("GENEMAP", "1") == "1"
FROZEN = os.environ.get("FROZEN", "1") == "1"
if REAL:
    if not (GENEMAP and FROZEN) or any(os.environ.get(k) for k in ("NBOOT", "NPERM", "NNULL")):
        sys.exit("The confirmatory run does not accept GENEMAP, FROZEN, NBOOT, NPERM or NNULL overrides.")
else:
    N_BOOT = int(os.environ.get("NBOOT", N_BOOT)); N_PERM = int(os.environ.get("NPERM", N_PERM))
    N_NULL = int(os.environ.get("NNULL", N_NULL))
GEO_DIR = os.environ.get("GEO_DIR", "geo_cache")
OUT_DIR = os.environ.get("OUT_DIR", "prereg_out")
SPEC = {"D": "GSE1428|Older|Young", "S": "GSE9103|Old sedentary|Young sedentary",
        "L": "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young"}
RX = "AGEX_[A-Z]+_T[0-9]_([0-9]+)_"   # participant number in GSE28422 sample titles
if not REAL and not FROZEN:            # synthetic fixtures bring their own cohorts
    SPEC = {k: os.environ.get(k, v) for k, v in SPEC.items()}
    RX = os.environ.get("RX", RX)
# unit-test switch: unshuffled labels are accepted only for synthetic discovery cohorts
SHUFFLED = PRETEST and not (os.environ.get("FIXTURE_UNSHUFFLED") == "1" and not FROZEN and not SPEC["D"].startswith("GSE"))
os.makedirs(OUT_DIR, exist_ok=True)
STEM = os.path.join(OUT_DIR, {"LABELS_ONLY": "prespecified_test_LABELS", "PRETEST": "prespecified_test_PRETEST",
                              "CONFIRMATORY": "prespecified_test_RESULT"}[MODE])


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


GIT = {"commit": sh("git", "rev-parse", "HEAD"), "tags_at_head": sh("git", "tag", "--points-at", "HEAD").split(),
       "dirty_tracked_files": sh("git", "status", "--porcelain", "--untracked-files=no").splitlines()}
RERUN_REASON = os.environ.get("RERUN_AFTER_FAILURE", "").strip()
if REAL:
    if not GIT["commit"]:
        sys.exit("Not a git repository: the confirmatory run must be made from the tagged commit.")
    if GIT["dirty_tracked_files"]:
        sys.exit("Tracked files differ from the commit:\n  " + "\n  ".join(GIT["dirty_tracked_files"]))
    if TAG not in GIT["tags_at_head"]:
        sys.exit(f"HEAD ({GIT['commit'][:10]}) is not tagged {TAG}.")
    if os.path.exists(STEM + ".json"):
        sys.exit(f"{STEM}.json already exists. The confirmatory test is run once; nothing was done.")
    if os.path.exists(STEM + ".partial.log") and not RERUN_REASON:
        sys.exit(f"{STEM}.partial.log shows an earlier attempt that did not finish. Read it. If a software failure "
                 "produced no results, record the reason and re-run with RERUN_AFTER_FAILURE='<reason>'.")


class Tee:
    def __init__(self, path):
        self.f, self.o = open(path, "a" if (REAL and RERUN_REASON) else "w"), sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


LOG_PATH = STEM + (".partial.log" if REAL else ".log")
sys.stdout = Tee(LOG_PATH)
T0 = time.time()
print("=" * 100)
print(f"Pre-specified test, plan v{PLAN_VERSION}   mode: {MODE}   {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC")
print(f"commit {GIT['commit'] or 'n/a'}   tags at HEAD: {', '.join(GIT['tags_at_head']) or 'none'}"
      f"   tracked files modified: {len(GIT['dirty_tracked_files'])}")
if RERUN_REASON:
    print(f"RE-RUN AFTER FAILURE, reason given: {RERUN_REASON}")
if PRETEST and SHUFFLED:
    print("*** PRETEST: the age labels of every new cohort are SHUFFLED (balanced against the true labels). Nothing below is a result. ***")
if PRETEST and not SHUFFLED:
    print("*** SYNTHETIC FIXTURES, labels not shuffled (unit test of the decision rules) ***")
if not REAL and (not FROZEN or not GENEMAP or (N_BOOT, N_PERM, N_NULL) != (2000, 10000, 2000)):
    print(f"*** non-frozen settings in use (FROZEN={int(FROZEN)}, GENEMAP={int(GENEMAP)}, "
          f"bootstrap {N_BOOT}, permutations {N_PERM}, null panels {N_NULL}) ***")
print("=" * 100)
RES = {"plan_version": PLAN_VERSION, "mode": MODE, "labels_shuffled": bool(PRETEST and SHUFFLED), "git": GIT, "rerun_reason": RERUN_REASON,
       "settings": {"n_boot": N_BOOT, "n_perm": N_PERM, "n_null": N_NULL, "frozen": FROZEN, "genemap": GENEMAP},
       "files": {}, "labels": {}, "cohorts": {}}


# ================================ annotation and labels ================================
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def platform_of(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("!Sample_platform_id"):
                toks = [t.strip().strip('"') for t in ln.split("\t")[1:]]
                if toks and toks[0]:
                    return toks[0]
            if ln.startswith("!series_matrix_table_begin"):
                break
    m = re.search(r"-(GPL\d+)[_.]", os.path.basename(path))
    return m.group(1) if m else series_platform_id(path)


def fields(meta):
    """{'title': ..., 'source': ..., 'characteristics': ..., 'description': ...} of one sample."""
    out = {}
    for part in re.split(r"\s;\s(?=!Sample_)", meta):
        key, _, val = part.partition(": ")
        name = key.replace("!Sample_", "").replace("_ch1", "").replace("_name", "")
        out[name] = val.strip()
    return out


def first_int(pattern, text):
    m = re.search(pattern, text, re.I)
    return int(m.group(1)) if m else None


def label_gse8479(meta):
    """Sample Group: Y = young, O = older adults at baseline, OE = older after training (excluded)."""
    m = re.search(r"sample\s*group\s*[:=]\s*([A-Za-z]+)", meta, re.I)
    tok = m.group(1).upper() if m else None
    return {"Y": "young", "O": "old", "OE": "excluded"}.get(tok)


def age_yr_old(meta):
    return first_int(r"(\d{2})\s*-?\s*(?:yrs?|years?)[\s-]*old", meta)


def label_u133a(meta, young_letter, old_letter):
    """GSE362 / GSE674: age from '<n> yr old' (<= 29 young, >= 65 old); title letter as cross-check."""
    age = age_yr_old(meta)
    by_age = None if age is None else ("young" if age <= 29 else "old" if age >= 65 else "excluded")
    t = fields(meta).get("title", "").strip().upper()[:1]
    by_title = "young" if t == young_letter else "old" if t == old_letter else None
    if not re.match(r"^[A-D]\s*\d+\b", fields(meta).get("title", "").strip(), re.I):
        by_title = None
    if by_age and by_title and by_age != by_title:
        return None                                   # contradiction: stop and inspect
    return by_age or by_title


def label_gse25941(meta):
    """Young / old from the first field that names exactly one of them; then title code; then numeric age."""
    f = fields(meta)
    for key in ("characteristics", "title", "source", "description"):
        txt = f.get(key, "")
        hit = {("young" if w.lower().startswith("y") else "old")
               for w in re.findall(r"(?<![A-Za-z])(young|old(?:er)?|elderly)(?![A-Za-z])", txt, re.I)}
        if len(hit) == 1:
            return hit.pop()
    m = re.search(r"(?<![A-Za-z])([YO])[MFW](?![a-z])", f.get("title", ""))
    if m:
        return "young" if m.group(1) == "Y" else "old"
    age = first_int(r"(?<![a-z])age[^:;|0-9]*[:=]\s*(\d+)", meta)
    if age is not None:
        return "young" if age <= YOUNG_MAX else "old" if age >= OLD_MIN else "excluded"
    return None


def age_gse5086(meta):
    age = first_int(r"(?<![a-z])age[^:;|0-9]*[:=]\s*(\d+)", meta)
    if age is None:
        age = first_int(r"(\d{2})\s*-?\s*(?:yrs?|years?|y\.?o\.?)(?![a-z])", meta)
    return age


def is_rectus(meta):
    """GSE5086 source text: '... taken from rectus abdominis' against '... other anatomical region: NON-rectus abdominis'."""
    src = fields(meta).get("source", "")
    return bool(re.search(r"rectus abdominis", src, re.I)) and not re.search(r"non-?\s*rectus|other anatomical", src, re.I)


SERIES = {}
def series(gse):
    if gse not in SERIES:
        path = os.path.join(GEO_DIR, FILES[gse])
        if not os.path.exists(path):
            sys.exit(f"missing {path}")
        X, probes, sids, meta = parse_series_matrix(path)
        SERIES[gse] = {"X": X, "probes": list(probes), "sids": list(sids), "meta": list(meta),
                       "gpl": platform_of(path), "path": path}
        RES["files"][gse] = {"file": FILES[gse], "sha256": sha256(path), "platform": SERIES[gse]["gpl"],
                             "arrays": len(sids), "probes": len(probes)}
    return SERIES[gse]


P2G = {}
def probe_map(gpl):
    if gpl not in P2G:
        P2G[gpl] = load_gpl_probe2gene(gpl, destdir=GEO_DIR)
    return P2G[gpl]


def gene_matrix(S, keep):
    """Rows `keep` of a series at gene level: impute, then highest-variance probe per gene."""
    X = S["X"][np.asarray(keep)]
    ok = ~np.all(np.isnan(X), axis=0)
    X, probes = audit._impute_cols(X[:, ok]), [p for p, k in zip(S["probes"], ok) if k]
    if not GENEMAP:
        return X, probes
    Xg, genes = collapse_probes_to_genes(X, probes, probe_map(S["gpl"]), method="variance")
    return Xg, list(genes)


def show_labels(gse, groups, extra=""):
    S = series(gse)
    cnt = {g: sum(1 for x in groups if x == g) for g in ("young", "old", "excluded")}
    none = [i for i, x in enumerate(groups) if x is None]
    exp = EXPECT[gse]
    ok = not none and all(cnt[g] == exp[g] for g in ("young", "old", "excluded"))
    print(f"\n{gse}  ({S['gpl']}, {len(S['sids'])} arrays, {len(S['probes'])} probes)")
    print(f"  young {cnt['young']} (expected {exp['young']}), old {cnt['old']} (expected {exp['old']}), "
          f"excluded {cnt['excluded']} (expected {exp['excluded']}), not recognised {len(none)}"
          f"   -> {'OK' if ok else 'MISMATCH'}{extra}")
    RES["labels"][gse] = {"counts": cnt, "unrecognised": len(none), "ok": ok,
                          "map": {s: g for s, g in zip(S["sids"], groups)}}
    if LABELS_ONLY or not ok:
        shown = {}
        for i, g in enumerate(groups):
            shown[g] = shown.get(g, 0) + 1
            if shown[g] <= (6 if g is None else 2):
                print(f"    [{g}] {S['sids'][i]}: {S['meta'][i][:230]}")
    return ok


def pool_coverage(gse):
    S = series(gse)
    if not GENEMAP:
        return
    first = lambda g: str(g).split("///")[0].split("/")[0].strip()
    pm = probe_map(S["gpl"])
    genes = {first(g) for g in pm.values()}
    onchip = {first(pm.get(p, "")) for p in S["probes"]}
    miss = [g for g in POOL if g not in onchip]
    print(f"  pool genes with a probe in this file: {len(POOL) - len(miss)} of {len(POOL)}"
          + (f"; missing: {', '.join(miss)}" if miss else "") + f"   (annotation lists {len(genes)} symbols)")
    for name, pg in PANELS.items():
        have = [g for g in pg if g in onchip]
        print(f"    {name:<15s} {len(have)} of {len(pg)} genes" + ("" if len(have) == len(pg) else f" (missing {', '.join(g for g in pg if g not in onchip)})"))
    RES["labels"][gse]["pool_genes_missing"] = miss


print("\n### 1. Label maps (sample annotation only)")
G8479 = [label_gse8479(m) for m in series("GSE8479")["meta"]]
G362 = [label_u133a(m, "A", "B") for m in series("GSE362")["meta"]]
G674 = [label_u133a(m, "C", "D") for m in series("GSE674")["meta"]]
G25941 = [label_gse25941(m) for m in series("GSE25941")["meta"]]
labels_ok = True
for gse, grp in (("GSE8479", G8479), ("GSE362", G362), ("GSE674", G674), ("GSE25941", G25941)):
    labels_ok &= show_labels(gse, grp)
    pool_coverage(gse)
S5 = series("GSE5086")
AGE5 = [age_gse5086(m) for m in S5["meta"]]
RECT5 = np.array([is_rectus(m) for m in S5["meta"]])
a5 = np.array([np.nan if a is None else a for a in AGE5], float)
got5 = {"n": int(np.sum(~np.isnan(a5))), "old": int(np.sum(a5 >= OLD_MIN)), "young": int(np.sum(a5 <= YOUNG_MAX)),
        "rectus": int(RECT5.sum()), "rectus_old": int(np.sum((a5 >= OLD_MIN) & RECT5)),
        "rectus_young": int(np.sum((a5 <= YOUNG_MAX) & RECT5))}
ok5 = got5 == EXPECT["GSE5086"] and len(AGE5) == EXPECT["GSE5086"]["n"]
labels_ok &= ok5
print(f"\nGSE5086  ({S5['gpl']}, {len(S5['sids'])} arrays, {len(S5['probes'])} probes)")
print("  " + ", ".join(f"{k} {got5[k]} (expected {EXPECT['GSE5086'][k]})" for k in got5) + f"   -> {'OK' if ok5 else 'MISMATCH'}")
if not np.all(np.isnan(a5)):
    print(f"  age range {np.nanmin(a5):.0f} to {np.nanmax(a5):.0f} y")
RES["labels"]["GSE5086"] = {"counts": got5, "ok": bool(ok5),
                            "map": {s: [a, bool(r)] for s, a, r in zip(S5["sids"], AGE5, RECT5)}}
if LABELS_ONLY or not ok5:
    for i in list(np.where(np.isnan(a5))[0][:4]) + [0, 1, 2]:
        print(f"    [age {AGE5[i]}, rectus {bool(RECT5[i])}] {S5['sids'][i]}: {S5['meta'][i][:230]}")
pool_coverage("GSE5086")


def record_environment():
    import platform, scipy, sklearn
    RES["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                       "scikit-learn": sklearn.__version__}
    for spec in SPEC.values():
        parts = spec.split("|")
        path = parts[3] if len(parts) > 3 and parts[3] else os.path.join(GEO_DIR, f"{parts[0]}_series_matrix.txt.gz")
        if os.path.exists(path):
            RES["files"][parts[0]] = {"file": os.path.basename(path), "sha256": sha256(path)}
    for gpl in sorted(set(P2G) | {"GPL96", "GPL570"}):
        path = os.path.join(GEO_DIR, f"{gpl}.annot.gz")
        if os.path.exists(path):
            RES["files"][gpl] = {"file": os.path.basename(path), "sha256": sha256(path)}


def finish(complete=True):
    """Write the JSON. In the confirmatory run the result files get their final names only when
    the analysis ran to the end; a stop before any outcome leaves '.partial.log' and '.stopped.json'."""
    record_environment()
    RES["minutes"] = round((time.time() - T0) / 60, 2)
    RES["complete"] = complete
    jpath = STEM + (".json" if complete or not REAL else ".stopped.json")
    with open(jpath, "w") as fh:
        json.dump(RES, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    sys.stdout.flush()
    lpath = LOG_PATH
    if REAL and complete:
        lpath = STEM + ".log"
        os.replace(LOG_PATH, lpath)
    sys.stdout.o.write(f"\nwritten: {jpath} and {lpath}   ({RES['minutes']} min)\n")


if LABELS_ONLY:
    print("\nLABELS_ONLY: stopping before any expression value is analysed."
          + ("" if labels_ok else "\nAt least one label map does not match the plan. Fix the rule before the freeze."))
    finish(); sys.exit(0)
if not labels_ok:
    print("\nSTOP: a label map does not match the counts fixed in the plan. No expression value was analysed.")
    finish(complete=False); sys.exit(2)

# ================================ discovery cohort and frozen panels ================================
print("\n### 2. Discovery cohort and frozen objects")
os.environ["SQ_NORMALIZE"] = "quantile"
disc = audit.load_from_spec(SPEC["D"], destdir=GEO_DIR, gene_map=GENEMAP)
old_vals = [audit.load_from_spec(SPEC[k], destdir=GEO_DIR, gene_map=GENEMAP) for k in ("S", "L")]
A = audit.restrict(disc.ds, audit.shared_genes([disc.ds] + [v.ds for v in old_vals]))
cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=NPOOL, k=K)
cand = list(cand_ds.gene_names)
pick = lambda x: [cand[i] for i in np.where(np.asarray(x) == 1)[0]]
regen = {"relevance only": pick(audit.exact_qubo_minimum(build_mrmr_qubo(rel, red, k=K, beta=0.0))[0]),
         "QUBO optimum": pick(audit.exact_qubo_minimum(qubo)[0]),
         "greedy mRMR": pick(solve_greedy_mrmr(rel, red, K)),
         "LASSO": pick(solve_lasso(cand_ds.X, cand_ds.y, K))}
if FROZEN:
    same = sorted(cand) == sorted(POOL) and all(sorted(regen[k]) == sorted(PANELS[k]) for k in PANELS)
    print(f"  pool and four panels regenerated from the normalised discovery cohort: {'identical to the frozen lists' if same else 'DIFFERENT'}")
    if not same:
        print(f"    pool only in plan: {sorted(set(POOL) - set(cand))}; only regenerated: {sorted(set(cand) - set(POOL))}")
        for k in PANELS:
            if sorted(regen[k]) != sorted(PANELS[k]):
                print(f"    {k}: plan {sorted(PANELS[k])} / regenerated {sorted(regen[k])}")
        print("STOP: the code at this commit does not reproduce the frozen objects. No new cohort was analysed.")
        finish(complete=False); sys.exit(3)
else:
    POOL, PANELS = cand, regen
    print("  FROZEN=0: pool and panels taken from the pipeline (synthetic fixtures only)")
for k, v in PANELS.items():
    print(f"  {k:<15s} {', '.join(v)}")
RES["frozen"] = {"pool": list(POOL), "panels": PANELS, "discovery_genes": len(A.gene_names),
                 "discovery_n": [int(A.y.sum()), int((A.y == 0).sum())]}
A_IDX = {g: i for i, g in enumerate(A.gene_names)}


# ================================ statistics ================================
def auc_rows(S, y):
    return audit.batched_auc(np.atleast_2d(S), y)


def boot_index(strata, n_boot, seed):
    """Resample test samples with replacement, within strata."""
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, len(strata)), dtype=np.intp)
    for s in np.unique(strata):
        m = np.where(strata == s)[0]
        idx[:, m] = m[rng.integers(0, len(m), (n_boot, len(m)))]
    return idx


def perm_p(score, y, strata, n_perm, seed, stat="auc", x=None):
    """One-sided permutation p; labels (or ages) shuffled within strata."""
    rng = np.random.default_rng(seed)
    if stat == "auc":
        r = rankdata(score); n1 = int(y.sum()); n0 = len(y) - n1
        obs = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        Y = np.tile(y, (n_perm, 1))
        for s in np.unique(strata):
            m = np.where(strata == s)[0]
            Y[:, m] = rng.permuted(Y[:, m], axis=1)
        null = (Y @ r - n1 * (n1 + 1) / 2) / (n1 * n0)
    else:
        rs, rx = rankdata(score), rankdata(x)
        rs = (rs - rs.mean()) / rs.std(); rx = (rx - rx.mean()) / rx.std()
        obs = float(rs @ rx) / len(rs)
        null = np.array([rs @ rng.permutation(rx) for _ in range(n_perm)]) / len(rs)
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def needed(n):
    return {8: 6, 6: 5}.get(n, int(np.ceil(0.75 * n)))


def evaluate(name, blocks, with_nulls=True):
    """blocks: list of (genes, X, y). Features are z-scored within each block, the classifier is
    trained once on the discovery cohort, and the blocks are pooled for every statistic."""
    U = [g for g in A.gene_names if all(g in b[0] for b in blocks)]
    cols = [[{g: i for i, g in enumerate(b[0])}[g] for g in U] for b in blocks]
    XA = A.X[:, [A_IDX[g] for g in U]]
    ok = (XA.std(0) > 0) & np.all([b[1][:, c].std(0) > 0 for b, c in zip(blocks, cols)], axis=0)
    U = [g for g, k in zip(U, ok) if k]
    Ztr, ytr = audit.zscore(XA[:, ok]), A.y
    Zte = np.vstack([audit.zscore(b[1][:, c][:, ok]) for b, c in zip(blocks, cols)])
    y = np.concatenate([np.asarray(b[2], int) for b in blocks])
    strata = np.concatenate([np.full(len(b[2]), j) for j, b in enumerate(blocks)])
    ui = {g: i for i, g in enumerate(U)}
    n1, n0 = int(y.sum()), int((y == 0).sum())
    out = {"n_old": n1, "n_young": n0, "genes_in_universe": len(U), "panels": {}, "nulls": {}}
    print(f"\n  {name}: {n1} old / {n0} young; {len(U)} genes shared with the discovery cohort; "
          f"pool genes measured {sum(g in ui for g in POOL)} of {len(POOL)}")
    B = boot_index(strata, N_BOOT, SEED_BOOT)
    valid = np.array([len(np.unique(y[b])) == 2 for b in B])
    scores = {}
    for pn, pg in PANELS.items():
        have = [g for g in pg if g in ui]
        rec = {"genes_used": have, "genes_missing": [g for g in pg if g not in ui]}
        if len(have) < needed(len(pg)):
            rec["evaluable"] = False
            print(f"    {pn:<15s} NOT EVALUABLE ({len(have)} of {len(pg)} genes measured)")
            if len(have) >= 3:          # shown for transparency only; enters no rule, no percentile, no comparison
                s = audit.panel_scores(Ztr, ytr, Zte, [ui[g] for g in have])
                bo = np.array([audit.auc(y[b], s[b]) if v else np.nan for b, v in zip(B, valid)])
                rec["reduced_panel_descriptive"] = {"n_genes": len(have), "auc": audit.auc(y, s), "ci": ci(bo)}
                print(f"    {'':<15s} descriptive only, the {len(have)} measured genes: AUC {rec['reduced_panel_descriptive']['auc']:.3f} "
                      f"[{rec['reduced_panel_descriptive']['ci'][0]:.3f}, {rec['reduced_panel_descriptive']['ci'][1]:.3f}]")
        else:
            idx = [ui[g] for g in have]
            s = audit.panel_scores(Ztr, ytr, Zte, idx)
            scores[pn] = s
            bo = np.array([audit.auc(y[b], s[b]) if v else np.nan for b, v in zip(B, valid)])
            rec.update(evaluable=True, auc=audit.auc(y, s), ci=ci(bo),
                       p_perm=perm_p(s, y, strata, N_PERM, SEED_PERM), boot=bo)
            if len(blocks) > 1:
                rec["auc_by_block"] = [audit.auc(y[strata == j], s[strata == j]) for j in range(len(blocks))]
            print(f"    {pn:<15s} AUC {rec['auc']:.3f} [{rec['ci'][0]:.3f}, {rec['ci'][1]:.3f}]  permutation p {rec['p_perm']:.4f}"
                  + (f"  ({len(have)} of {len(pg)} genes)" if rec["genes_missing"] else "")
                  + ("  by stratum: " + ", ".join(f"{a:.3f}" for a in rec["auc_by_block"]) if len(blocks) > 1 else ""))
        out["panels"][pn] = rec
    if "QUBO optimum" in scores and PRIMARY in scores:
        d = out["panels"]["QUBO optimum"]["boot"] - out["panels"][PRIMARY]["boot"]
        out["h4"] = {"diff": out["panels"]["QUBO optimum"]["auc"] - out["panels"][PRIMARY]["auc"], "ci": ci(d)}
        print(f"    QUBO optimum minus relevance only: {out['h4']['diff']:+.3f} [{out['h4']['ci'][0]:+.3f}, {out['h4']['ci'][1]:+.3f}]")
    for rec in out["panels"].values():
        rec.pop("boot", None)
    if not with_nulls:
        return out
    allU, poolU = np.arange(len(U)), np.array([ui[g] for g in POOL if g in ui])
    sizes = sorted({K, 6} | {len(r["genes_used"]) for r in out["panels"].values() if r.get("evaluable")})
    for size in sizes:
        if size > len(poolU):
            continue
        SC = []
        for src, seed in ((allU, SEED_GENOME), (poolU, SEED_POOL)):
            rng = np.random.default_rng(seed)
            combos = np.array([rng.choice(src, size, replace=False) for _ in range(N_NULL)])
            S = np.empty((N_NULL, len(y)))
            for s0 in range(0, N_NULL, 500):
                c = combos[s0:s0 + 500]
                W, _ = audit.batched_logreg(Ztr, ytr, c)
                S[s0:s0 + 500] = audit.batched_scores(Zte, c, W)
            SC.append(S)
        g_auc, p_auc = auc_rows(SC[0], y), auc_rows(SC[1], y)
        both = np.vstack(SC)
        dboot = np.full(N_BOOT, np.nan)
        for i, (b, v) in enumerate(zip(B, valid)):
            if v:
                a = auc_rows(both[:, b], y[b])
                dboot[i] = a[N_NULL:].mean() - a[:N_NULL].mean()
        rec = {"genome_mean": float(g_auc.mean()), "genome_5_95": [float(np.percentile(g_auc, 5)), float(np.percentile(g_auc, 95))],
               "pool_mean": float(p_auc.mean()), "pool_5_95": [float(np.percentile(p_auc, 5)), float(np.percentile(p_auc, 95))],
               "gap": float(p_auc.mean() - g_auc.mean()), "gap_ci": ci(dboot)}
        out["nulls"][size] = rec
        print(f"    {size}-gene random panels: genome {rec['genome_mean']:.3f} (5-95% {rec['genome_5_95'][0]:.3f}-{rec['genome_5_95'][1]:.3f}), "
              f"pool {rec['pool_mean']:.3f} ({rec['pool_5_95'][0]:.3f}-{rec['pool_5_95'][1]:.3f}); "
              f"pool minus genome {rec['gap']:+.3f} [{rec['gap_ci'][0]:+.3f}, {rec['gap_ci'][1]:+.3f}]")
        for pn, r in out["panels"].items():
            if r.get("evaluable") and len(r["genes_used"]) == size:
                r["pct_pool"] = float(100 * np.mean(p_auc <= r["auc"]))
                r["pct_genome"] = float(100 * np.mean(g_auc <= r["auc"]))
    print("    percentile among random panels of the same size (genome / pool): "
          + "; ".join(f"{pn} {r['pct_genome']:.0f} / {r['pct_pool']:.0f}" for pn, r in out["panels"].items() if "pct_pool" in r))
    return out


def offset(Xdep, y):
    """Share of genes lower in old muscle (Welch t < 0) and AUC of the per-array median."""
    def share(X):
        a, b = X[y == 1], X[y == 0]
        t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)
        return float(100 * np.mean(t < 0))
    lin = bool(np.percentile(Xdep, 99) > 50)
    Xl = np.log2(np.clip(Xdep, 1.0, None)) if lin else Xdep
    return {"share_lower_in_old": share(Xdep), "share_lower_in_old_log2": share(Xl), "deposited_scale_linear": lin,
            "auc_array_median": audit.auc(y, np.median(Xl, axis=1))}


def shuffle(y, seed_offset):
    """Pretest labels that are unrelated to the true ones by construction, not merely on average.
    Two groups: the pretend 'old' label is handed out in the same proportion inside the truly old and the
    truly young. Continuous age: of 1,000 random permutations the one least correlated with the true ages."""
    y = np.asarray(y)
    if not SHUFFLED:
        return y
    rng = np.random.default_rng(SEED_SHUFFLE + seed_offset)
    if set(np.unique(y).tolist()) <= {0, 1}:
        i1, i0 = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
        k1 = int(round(len(i1) * len(i1) / len(y)))
        new = np.zeros_like(y)
        new[i1[:k1]] = 1; new[i0[:len(i1) - k1]] = 1
        return new
    cands = [rng.permutation(y) for _ in range(1000)]
    return min(cands, key=lambda c: abs(spearmanr(c, y).correlation))


ARMS = (("normalised", "quantile"), ("as deposited", "none"))
def arm_X(X, mode):
    return audit.normalize_samples(X, mode)


# ================================ S1 identity check (labels not used) ================================
print("\n### 3. GSE25941 against GSE28422: are the same biopsies or the same people in both records?")
S25 = series("GSE25941")
keep25 = [i for i, g in enumerate(G25941) if g in ("young", "old")]
X25dep, genes25 = gene_matrix(S25, keep25)
X25n = arm_X(X25dep, "quantile")
Lc = old_vals[1]
ids_L, how = audit.resolve_participants(Lc, subject_regex=RX, verbose=False)
flag25 = np.zeros(len(keep25), dtype=bool)
ident = {"participants_in_GSE28422_resolved": ids_L is not None}
shared = [g for g in Lc.ds.gene_names if g in set(genes25)]
if ids_L is None or len(shared) < 200:
    print("  participants of GSE28422 could not be resolved, or too few shared genes: check not possible;"
          " GSE25941 is reported as not independent.")
    ident["possible"] = False
else:
    # Person-specific expression. Genes are ranked by how reproducible they are between two biopsies of one
    # person in GSE28422 (intraclass correlation after removing age-group means); the 300 most reproducible
    # genes form the fingerprint. Calibration leaves each participant out in turn, gene choice included.
    # Threshold: 99th percentile of the best match that a left-out array finds among OTHER participants.
    NFP = 300
    li = {g: i for i, g in enumerate(Lc.ds.gene_names)}; si = {g: i for i, g in enumerate(genes25)}
    XL = audit._impute_cols(np.asarray(Lc.ds.X, float))[:, [li[g] for g in shared]]
    XS = X25n[:, [si[g] for g in shared]]
    yL, yS = np.asarray(Lc.ds.y), np.array([1 if G25941[i] == "old" else 0 for i in keep25])
    rowz = lambda C: (C - C.mean(1, keepdims=True)) / (C.std(1, keepdims=True) + 1e-12)

    def centre(M, y, use=None):
        C = M.copy()
        for v in (0, 1):
            C[y == v] -= M[(y == v) & (np.ones(len(y), bool) if use is None else use)].mean(0)
        return C

    def icc(C, ids):
        first, second = [], []
        for u in np.unique(ids):
            m = np.where(ids == u)[0]
            if len(m) >= 2:
                first.append(m[0]); second.append(m[1])
        a_, b_ = C[first], C[second]
        msb = 2.0 * ((a_ + b_) / 2.0).var(0, ddof=1)
        msw = ((a_ - b_) ** 2).mean(0) / 2.0
        return (msb - msw) / (msb + msw + 1e-12)

    null_best, same = np.full(len(ids_L), np.nan), []
    for pid in np.unique(ids_L):
        out_ = ids_L == pid
        C = centre(XL, yL, use=~out_)
        g = np.argsort(-icc(C[~out_], ids_L[~out_]))[:NFP]
        Z = rowz(C[:, g] / (C[~out_][:, g].std(0) + 1e-12))
        R = Z[out_] @ Z.T / len(g)
        null_best[out_] = R[:, ~out_].max(1)
        if out_.sum() >= 2:
            same.append(float(R[0, np.where(out_)[0][1]]))
    same = np.array(same)
    CL, CS = centre(XL, yL), centre(XS, yS)
    icc_all = icc(CL, ids_L)
    top = np.argsort(-icc_all)[:NFP]
    ZL = rowz(CL[:, top] / (CL[:, top].std(0) + 1e-12)); ZS = rowz(CS[:, top] / (CS[:, top].std(0) + 1e-12))
    best = (ZS @ ZL.T / len(top)).max(1)
    thr = float(np.percentile(null_best, 99))
    sens = float(np.mean(same >= thr)) if len(same) else float("nan")
    flag25 = best >= thr
    conclusive = bool(len(same) >= 5 and sens >= 0.80)
    ident.update(possible=conclusive, genes=int(len(top)), same_person_pairs=int(len(same)),
                 same_person_r_median=float(np.median(same)) if len(same) else None,
                 different_person_best_match_median=float(np.median(null_best)), threshold=thr, sensitivity=sens,
                 flagged=int(flag25.sum()), r_above_0_9=int(np.sum(best > 0.9)), best_match_r=best, flag=flag25,
                 fingerprint_top_genes=[shared[i] for i in top[:25]], fingerprint_icc_min=float(icc_all[top].min()),
                 genes_icc_above_0_8=int(np.sum(icc_all > 0.8)))
    print(f"  fingerprint: {len(top)} genes most reproducible within a person in GSE28422 (ICC {icc_all[top].min():.2f} to "
          f"{icc_all[top].max():.2f}; {int(np.sum(icc_all > 0.8))} genes above 0.8); first 15: {', '.join(shared[i] for i in top[:15])}")
    print(f"  calibration inside GSE28422, each participant left out in turn: two biopsies of one person ({len(same)} pairs), "
          f"median r {np.median(same):.2f}, lowest {same.min():.2f}; best match with a different person, median r "
          f"{np.median(null_best):.2f}, 99th percentile {thr:.2f} (threshold); {100 * sens:.0f}% of same-person pairs reach the threshold")
    print(f"  GSE25941: {flag25.sum()} of {len(flag25)} arrays have a match in GSE28422 at or above the threshold "
          f"({int(np.sum(best > 0.9))} with r > 0.9); best-match r: median {np.median(best):.2f}, range {best.min():.2f} to {best.max():.2f}")
    print(f"  flagged: {int(yS[flag25].sum())} old, {int((yS[flag25] == 0).sum())} young; "
          f"not flagged: {int(yS[~flag25].sum())} old, {int((yS[~flag25] == 0).sum())} young")
    if not conclusive:
        print("  NOTE: fewer than 80% of same-person pairs reach the threshold, so the check cannot establish independence;"
              " no 'not flagged' subset is reported.")
RES["identity_check"] = ident

# ================================ the test, two arms ================================
y8479 = np.array([1 if G8479[i] == "old" else 0 for i in range(len(G8479)) if G8479[i] in ("young", "old")])
keep8479 = [i for i, g in enumerate(G8479) if g in ("young", "old")]
keep362 = [i for i, g in enumerate(G362) if g in ("young", "old")]
keep674 = [i for i, g in enumerate(G674) if g in ("young", "old")]
y362 = np.array([1 if G362[i] == "old" else 0 for i in keep362])
y674 = np.array([1 if G674[i] == "old" else 0 for i in keep674])
y25 = np.array([1 if G25941[i] == "old" else 0 for i in keep25])
age5 = a5.copy()
y8479, y362, y674, y25 = shuffle(y8479, 1), shuffle(y362, 2), shuffle(y674, 3), shuffle(y25, 4)
age5 = shuffle(age5, 5)
RAW = {"GSE8479": gene_matrix(series("GSE8479"), keep8479), "GSE362": gene_matrix(series("GSE362"), keep362),
       "GSE674": gene_matrix(series("GSE674"), keep674), "GSE25941": (X25dep, genes25),
       "GSE5086": gene_matrix(S5, list(range(len(S5["sids"]))))}

print("\n### 4. Offset diagnostic of the new cohorts, values as deposited (H5)")
RES["h5"] = {}
m5 = (age5 >= OLD_MIN) | (age5 <= YOUNG_MAX)
for gse, yy, rows in (("GSE8479", y8479, None), ("GSE362", y362, None), ("GSE674", y674, None), ("GSE25941", y25, None),
                      ("GSE5086", (age5[m5] >= OLD_MIN).astype(int), m5)):
    X = RAW[gse][0] if rows is None else RAW[gse][0][rows]
    o = offset(X, yy)
    o["flag"] = not (H5_BAND[0] <= o["share_lower_in_old"] <= H5_BAND[1])
    RES["h5"][gse] = o
    print(f"  {gse:<9s} genes lower in old muscle {o['share_lower_in_old']:.1f}% (log2 scale {o['share_lower_in_old_log2']:.1f}%); "
          f"AUC of the array median {o['auc_array_median']:.3f}; {'FLAGGED' if o['flag'] else 'not flagged'}")

for arm, mode in ARMS:
    print("\n" + "#" * 100 + f"\n### 5. ARM: {arm}" + ("  (decision rules apply to this arm)" if arm == "normalised" else
          "  (new cohorts not normalised per array; same frozen classifier; reported in full, no decision rule)"))
    R = RES["cohorts"][arm] = {}
    N = {g: (arm_X(X, mode), genes) for g, (X, genes) in RAW.items()}
    print("\n PRIMARY COHORTS")
    R["P1 GSE8479"] = evaluate("P1  GSE8479", [(N["GSE8479"][1], N["GSE8479"][0], y8479)])
    R["P2 GSE362+GSE674"] = evaluate("P2  GSE362 (men) + GSE674 (women), standardised within series",
                                            [(N["GSE362"][1], N["GSE362"][0], y362), (N["GSE674"][1], N["GSE674"][0], y674)])
    print("\n SECONDARY COHORTS (supporting evidence, no decision rule)")
    R["S1 GSE25941, all arrays"] = evaluate("S1  GSE25941, all arrays (same laboratory and article as GSE28422; not independent)",
                                                   [(N["GSE25941"][1], N["GSE25941"][0], y25)])
    un = ~flag25
    left = (int(y25[un].sum()), int((y25[un] == 0).sum()))
    if not ident.get("possible"):
        R["S1 GSE25941, arrays not flagged"] = {"evaluable": False, "why": "identity check not possible"}
        print("\n  S1  GSE25941: identity check not possible or not conclusive; no independent subset is reported")
    elif min(left) < MIN_PER_GROUP:
        R["S1 GSE25941, arrays not flagged"] = {"evaluable": False, "n_old": left[0], "n_young": left[1]}
        print(f"\n  S1  GSE25941, arrays not flagged: {left[0]} old / {left[1]} young remain; fewer than "
              f"{MIN_PER_GROUP} per group, so the cohort is not evaluable as an independent one")
    else:
        R["S1 GSE25941, arrays not flagged"] = evaluate("S1  GSE25941, arrays not flagged by the identity check",
                                                         [(N["GSE25941"][1], N["GSE25941"][0][un], y25[un])])
    X5, g5 = N["GSE5086"]
    for tag, rows in (("all sites", np.ones(len(age5), bool)), ("rectus abdominis only", RECT5)):
        d = rows & m5
        key = f"S2 GSE5086, {tag}"
        R[key] = evaluate(f"S2  GSE5086, {tag}: {OLD_MIN} y and older against {YOUNG_MAX} y and younger",
                                [(g5, X5[d], (age5[d] >= OLD_MIN).astype(int))], with_nulls=(tag == "all sites"))
        # continuous endpoint: Spearman correlation of the panel score with age, standardised over these samples
        U = [g for g in A.gene_names if g in set(g5)]
        gi = {g: i for i, g in enumerate(g5)}
        XA, XT = A.X[:, [A_IDX[g] for g in U]], X5[rows][:, [gi[g] for g in U]]
        ok = (XA.std(0) > 0) & (XT.std(0) > 0)
        U = [g for g, k in zip(U, ok) if k]; ui = {g: i for i, g in enumerate(U)}
        Ztr, Zte, ag = audit.zscore(XA[:, ok]), audit.zscore(XT[:, ok]), age5[rows]
        Bi = boot_index(np.zeros(len(ag), int), N_BOOT, SEED_BOOT)
        R[key]["spearman_with_age"] = {}
        for pn, pg in PANELS.items():
            have = [g for g in pg if g in ui]
            if len(have) < needed(len(pg)):
                continue
            s = audit.panel_scores(Ztr, A.y, Zte, [ui[g] for g in have])
            rho = float(spearmanr(s, ag).correlation)
            bo = [spearmanr(s[b], ag[b]).correlation for b in Bi]
            p = perm_p(s, None, None, N_PERM, SEED_PERM, stat="spearman", x=ag)
            R[key]["spearman_with_age"][pn] = {"rho": rho, "ci": ci(bo), "p_perm": p, "n": int(len(ag))}
            print(f"    Spearman(score, age), n = {len(ag)}: {pn:<15s} {rho:+.3f} [{ci(bo)[0]:+.3f}, {ci(bo)[1]:+.3f}]  permutation p {p:.4f}")

# ================================ verdicts (normalised arm, primary cohorts) ================================
print("\n" + "=" * 100 + "\n### 6. Decision rules of the plan, normalised arm"
      + ("   *** PRETEST: labels shuffled, these lines only show that the rules execute ***" if SHUFFLED else ""))
Rn = RES["cohorts"]["normalised"]
prim = ["P1 GSE8479", "P2 GSE362+GSE674"]
V = {}
h1 = []
for c in prim:
    r = Rn[c]["panels"][PRIMARY]
    h1.append(None if not r.get("evaluable") else bool(r["auc"] > 0.5 and r["p_perm"] < ALPHA_H1))
    print(f"  H1  {c}: " + ("relevance-only panel not evaluable" if h1[-1] is None else
          f"AUC {r['auc']:.3f}, one-sided p {r['p_perm']:.4f} -> {'pass' if h1[-1] else 'fail'} (p < {ALPHA_H1})"))
npass = sum(1 for x in h1 if x)
V["H1"] = "supported" if npass == 2 else "partly supported" if npass == 1 else "not supported"
h2 = []
for c in prim:
    r = Rn[c]["nulls"].get(K)
    h2.append(None if r is None else bool(r["gap"] >= H2_MIN_GAP and r["gap_ci"][0] > 0))
    print(f"  H2  {c}: " + ("not evaluable" if r is None else
          f"pool minus genome {r['gap']:+.3f} [{r['gap_ci'][0]:+.3f}, {r['gap_ci'][1]:+.3f}] -> {'pass' if h2[-1] else 'fail'} (at least {H2_MIN_GAP:.2f}, interval above 0)"))
V["H2"] = "supported" if all(h2) else "partly supported" if any(h2) else "not supported"
above, outside = {}, []
for pn in PANELS:
    pc = [Rn[c]["panels"][pn].get("pct_pool") for c in prim]
    print(f"  H3  {pn:<15s} percentile among pool panels: " + ", ".join(f"{c} " + ("n/a" if p is None else f"{p:.0f}") for c, p in zip(prim, pc)))
    ev = [p for p in pc if p is not None]
    above[pn] = bool(ev) and all(p > H3_BAND[1] for p in ev)
    outside += [f"{pn} in {c} ({p:.0f})" for c, p in zip(prim, pc) if p is not None and not (H3_BAND[0] <= p <= H3_BAND[1])]
V["H3"] = ("contradicted (" + ", ".join(k for k, v in above.items() if v) + " above the 95th percentile in every primary cohort in which the panel is evaluable)"
           if any(above.values()) else "not contradicted" + ("; outside the 5th-95th band: " + "; ".join(outside) if outside else "; every panel inside the 5th-95th band"))
h4 = [Rn[c].get("h4") for c in prim]
for c, r in zip(prim, h4):
    print(f"  H4  {c}: " + ("not evaluable" if r is None else f"QUBO optimum minus relevance only {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"))
ev4 = [r for r in h4 if r is not None]
V["H4"] = ("not evaluable" if not ev4 else "contradicted" if all(r["ci"][0] > 0 for r in ev4) else "not contradicted") \
          + (f" (evaluable in {len(ev4)} of {len(prim)} primary cohorts)" if 0 < len(ev4) < len(prim) else "")
V["H5"] = "flagged: " + (", ".join(g for g, o in RES["h5"].items() if o["flag"]) or "none")
print()
for k in ("H1", "H2", "H3", "H4", "H5"):
    print(f"  {k}: {V[k]}")
RES["verdicts"] = V
if SHUFFLED:
    print("\n*** PRETEST finished: labels were shuffled. AUCs scatter around 0.5 and any 'pass' above is chance"
          " (about 1 in 40 per cohort for H1). ***")
finish()
