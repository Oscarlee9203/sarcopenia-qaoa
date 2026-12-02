"""
Audit utilities for QUBO-based gene-panel selection.

Three questions, each answered without relying on any single solver run:

1. Exhaustive landscape  -- for a fixed candidate pool, score EVERY panel of the
   sizes of interest by QUBO energy and by external AUC, so the position of any
   solver's answer (exact optimum, RQAOA, simulated annealing, greedy, LASSO,
   consensus panel) in the true distribution is known rather than sampled.
2. Noise decomposition   -- how much of the spread in external AUC comes from
   the test cohort (sampling noise) versus the panel / solver / seed.
3. Participant-level inference -- confidence intervals and permutation tests
   that respect repeated biopsies from the same participant.

Everything here is NumPy/SciPy/scikit-learn only; no GPU is needed.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data import ExpressionDataset
from .data_real import (
    build_expression_dataset, download_geo_matrix, labels_from_metadata,
    load_gpl_probe2gene, parse_series_matrix, series_platform_id,
)
from .infotheory import redundancy_matrix, relevance_vector
from .preprocess import prescreen_features, preprocess
from .qubo import QUBO, build_mrmr_qubo
from .validation import _impute_cols, _zscore


# ---------------------------------------------------------------------------
# Cohort loading that keeps sample IDs and metadata (needed for participants)
# ---------------------------------------------------------------------------

@dataclass
class Cohort:
    """An expression dataset plus the GEO sample IDs / metadata of its rows."""
    name: str
    ds: ExpressionDataset
    sample_ids: List[str]
    meta: List[str]


def parse_cohort_spec(spec: str) -> Dict[str, object]:
    """Parse 'GSE|case1,case2|control1,control2[|local_matrix_path]'."""
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) < 3:
        raise ValueError(f"cohort spec needs 'GSE|case,...|control,...': {spec!r}")
    return {
        "gse": parts[0],
        "case": [c.strip() for c in parts[1].split(",") if c.strip()],
        "control": [c.strip() for c in parts[2].split(",") if c.strip()],
        "matrix": parts[3] if len(parts) > 3 and parts[3] else None,
    }


def normalize_samples(X, mode: str = "quantile"):
    """Per-sample normalisation. 'log2' = log2 if the values look linear;
    'quantile' = that, then quantile-normalise every array to the mean profile."""
    X = _impute_cols(np.asarray(X, dtype=float))
    if mode in ("", "none"):
        return X
    if mode not in ("log2", "quantile"):
        raise ValueError(f"SQ_NORMALIZE must be none, log2 or quantile, not {mode!r}")
    if np.percentile(X, 99) > 50:
        X = np.log2(np.clip(X, 1.0, None))
    if mode == "log2":
        return X
    order = np.argsort(X, axis=1)
    ref = np.sort(X, axis=1).mean(0)
    out = np.empty_like(X)
    np.put_along_axis(out, order, np.broadcast_to(ref, X.shape), axis=1)
    return out


def load_cohort(gse: str, case: Sequence[str], control: Sequence[str],
                destdir: str = "./geo_cache", matrix_path: Optional[str] = None,
                gene_map: bool = True) -> Cohort:
    """Load a GEO case/control cohort, keeping per-row sample IDs and metadata.

    ``gene_map=False`` keeps probe-level features (offline tests, or series whose
    matrix is already gene-level).
    """
    path = matrix_path or download_geo_matrix(gse, destdir=destdir)
    Xp, probe_ids, sample_ids, meta = parse_series_matrix(path)
    p2g = None
    if gene_map:
        p2g = load_gpl_probe2gene(series_platform_id(path), destdir=destdir)
    kept, y = labels_from_metadata(sample_ids, meta, case, control)
    ds = build_expression_dataset(Xp, probe_ids, p2g, sample_ids, meta, case, control)
    if ds.n_samples != len(kept) or not np.array_equal(ds.y, y):
        raise RuntimeError("row order mismatch between dataset and metadata")
    import os
    mode = os.environ.get("SQ_NORMALIZE", "").strip().lower()
    if mode not in ("", "none"):
        ds = ExpressionDataset(X=normalize_samples(ds.X, mode), y=ds.y, gene_names=list(ds.gene_names))
        print(f"  {gse}: per-sample normalisation = {mode}")
    return Cohort(name=gse, ds=ds, sample_ids=[sample_ids[i] for i in kept],
                  meta=[meta[i] for i in kept])


def shared_genes(datasets: Sequence[ExpressionDataset]) -> List[str]:
    """Genes present in every dataset, in the order of the first."""
    common = set(datasets[0].gene_names)
    for d in datasets[1:]:
        common &= set(d.gene_names)
    return [g for g in datasets[0].gene_names if g in common]


def restrict(ds: ExpressionDataset, genes: Sequence[str]) -> ExpressionDataset:
    """Dataset restricted to ``genes`` (in that order), NaN column-mean imputed."""
    idx = {g: i for i, g in enumerate(ds.gene_names)}
    missing = [g for g in genes if g not in idx]
    if missing:
        raise KeyError(f"{len(missing)} gene(s) absent from cohort, e.g. {missing[:5]}")
    X = _impute_cols(ds.X[:, [idx[g] for g in genes]])
    return ExpressionDataset(X=X, y=ds.y.copy(), gene_names=list(genes))


# ---------------------------------------------------------------------------
# Candidate pool and QUBO (mirrors validation.select_panel)
# ---------------------------------------------------------------------------

def pool_qubo(disc: ExpressionDataset, n_pool: int = 24, k: int = 8,
              alpha: float = 1.0, beta: float = 1.0, mi_seed: int = 0):
    """Prescreen the discovery cohort to ``n_pool`` candidates and build the QUBO.

    Returns (candidate_dataset, relevance, redundancy, qubo). The candidate
    dataset is the preprocessed (z-scored) discovery cohort restricted to the
    pool, exactly as ``validation.select_panel`` constructs it.
    """
    d = prescreen_features(preprocess(disc), n_keep=n_pool)
    rel = relevance_vector(d.X, d.y, seed=mi_seed)
    red = redundancy_matrix(d.X)
    qubo = build_mrmr_qubo(rel, red, k=k, alpha=alpha, beta=beta)
    return d, rel, red, qubo


def enumerate_panels(n: int, size: int) -> np.ndarray:
    """All C(n, size) index combinations as an (N, size) int16 array."""
    count = int(_ncr(n, size))
    flat = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(n), size)),
                       dtype=np.int16, count=count * size)
    return flat.reshape(count, size)


def _ncr(n: int, r: int) -> int:
    from math import comb
    return comb(n, r)


def panel_masks(combos: np.ndarray) -> np.ndarray:
    """Bitmask (uint64) of each panel; bit i set <=> candidate i selected."""
    return (np.uint64(1) << combos.astype(np.uint64)).sum(axis=1, dtype=np.uint64)


def qubo_energies(qubo: QUBO, combos: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """QUBO energy of every panel in ``combos`` (vectorised)."""
    diag = np.diagonal(qubo.Q).astype(float)
    Qu = np.triu(qubo.Q, k=1)
    Qs = Qu + Qu.T
    out = np.empty(len(combos), dtype=float)
    for s in range(0, len(combos), chunk):
        c = combos[s:s + chunk].astype(np.intp)
        pair = Qs[c[:, :, None], c[:, None, :]].sum(axis=(1, 2)) / 2.0
        out[s:s + chunk] = diag[c].sum(axis=1) + pair + qubo.offset
    return out


def exact_qubo_minimum(qubo: QUBO, chunk_bytes: int = 256 * 2**20):
    """Certified global minimum of a QUBO over all 2^n bitstrings (n <= 32).

    Meet-in-the-middle: the variables are split in two halves; energies within
    each half are tabulated and the cross term is a matrix product, evaluated in
    row chunks. Returns (x, energy) with x a 0/1 int array.
    """
    n = qubo.n
    if n > 32:
        raise ValueError(f"n={n} too large for exhaustive certification (max 32)")
    diag = np.diagonal(qubo.Q).astype(float)
    Qu = np.triu(qubo.Q, k=1).astype(float)
    nA = n // 2
    nB = n - nA

    def bits(m: int) -> np.ndarray:
        return ((np.arange(1 << m, dtype=np.int64)[:, None] >> np.arange(m)) & 1).astype(float)

    XA, XB = bits(nA), bits(nB)
    eA = XA @ diag[:nA] + np.einsum("ia,ab,ib->i", XA, Qu[:nA, :nA], XA)
    eB = XB @ diag[nA:] + np.einsum("ia,ab,ib->i", XB, Qu[nA:, nA:], XB)
    M = XA @ Qu[:nA, nA:]                       # (2^nA, nB)
    rows = max(1, int(chunk_bytes // (8 * XB.shape[0])))
    best, bi, bj = np.inf, 0, 0
    for s in range(0, XA.shape[0], rows):
        E = eA[s:s + rows, None] + eB[None, :] + M[s:s + rows] @ XB.T
        j = int(np.argmin(E))
        r, c = divmod(j, E.shape[1])
        if E[r, c] < best:
            best, bi, bj = float(E[r, c]), s + r, c
    x = np.concatenate([XA[bi], XB[bj]]).astype(int)
    return x, best + float(qubo.offset)


# ---------------------------------------------------------------------------
# Batched L2 logistic regression (same objective as scikit-learn's default)
# ---------------------------------------------------------------------------

def batched_logreg(Ztr: np.ndarray, y: np.ndarray, combos: np.ndarray,
                   C: float = 1.0, max_iter: int = 60, tol: float = 1e-8):
    """Fit one L2-regularised logistic regression per panel, all at once.

    Minimises  sum_i logloss_i + ||w||^2 / (2C)  with an unpenalised intercept,
    i.e. the optimum that ``sklearn.linear_model.LogisticRegression(C=C)``
    approximates. Damped Newton iterations on a (B, s+1, s+1) batch.

    Ztr : (n, G) standardised training matrix; combos : (B, s) column indices.
    Returns (W, converged) with W of shape (B, s+1); the last column is the
    intercept.
    """
    from scipy.special import expit

    n = Ztr.shape[0]
    B, s = combos.shape
    X = np.empty((B, n, s + 1))
    X[:, :, :s] = Ztr[:, combos.astype(np.intp)].transpose(1, 0, 2)
    X[:, :, s] = 1.0
    yv = np.asarray(y, dtype=float)[None, :]
    reg = np.full(s + 1, 1.0 / C)
    reg[s] = 0.0
    ridge = np.diag(reg) + 1e-10 * np.eye(s + 1)

    def objective(w):
        eta = np.einsum("bns,bs->bn", X, w)
        return (np.logaddexp(0.0, eta) - yv * eta).sum(1) + 0.5 * (reg * w * w).sum(1), eta

    w = np.zeros((B, s + 1))
    f, eta = objective(w)
    done = np.zeros(B, dtype=bool)
    for _ in range(max_iter):
        p = expit(eta)
        g = np.einsum("bns,bn->bs", X, p - yv) + reg * w
        done = np.abs(g).max(1) <= tol
        if done.all():
            break
        Wt = p * (1.0 - p)
        H = np.matmul(X.transpose(0, 2, 1) * Wt[:, None, :], X) + ridge
        step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        step[done] = 0.0
        t = np.ones(B)
        for _ in range(40):                       # backtracking, per panel
            w_new = w - t[:, None] * step
            f_new, eta_new = objective(w_new)
            bad = (f_new > f + 1e-12) & ~done
            if not bad.any():
                break
            t[bad] *= 0.5
        w, f, eta = w_new, f_new, eta_new
    return w, done


def batched_scores(Zte: np.ndarray, combos: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Decision scores (B, n_test) of each panel's classifier on a test cohort."""
    s = combos.shape[1]
    Xt = Zte[:, combos.astype(np.intp)]           # (n_test, B, s)
    return np.einsum("nbs,bs->bn", Xt, W[:, :s]) + W[:, s][:, None]


def batched_auc(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ROC-AUC of every row of ``scores`` (B, n) against labels y; ties averaged."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(scores.shape[0], np.nan)
    ranks = rankdata(scores, axis=1)
    return (ranks[:, y].sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def landscape(Ztr: np.ndarray, ytr: np.ndarray, tests: Sequence[Tuple[np.ndarray, np.ndarray]],
              combos: np.ndarray, chunk: int = 20_000, progress=None):
    """Train AUC and external AUC of every panel in ``combos``.

    tests : list of (Z_test, y_test) standardised over the same candidate genes.
    Returns (train_auc, [test_auc per cohort], n_not_converged).
    """
    N = len(combos)
    tr = np.empty(N, dtype=np.float32)
    te = [np.empty(N, dtype=np.float32) for _ in tests]
    bad = 0
    for s in range(0, N, chunk):
        c = combos[s:s + chunk]
        W, ok = batched_logreg(Ztr, ytr, c)
        bad += int((~ok).sum())
        tr[s:s + chunk] = batched_auc(batched_scores(Ztr, c, W), ytr)
        for j, (Zt, yt) in enumerate(tests):
            te[j][s:s + chunk] = batched_auc(batched_scores(Zt, c, W), yt)
        if progress:
            progress(min(s + chunk, N), N)
    return tr, te, bad


def panel_scores(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, idx: Sequence[int],
                 exact: bool = False) -> np.ndarray:
    """Decision scores of ONE panel on a test cohort.

    Uses scikit-learn's LogisticRegression (the estimator behind every number
    reported so far) unless ``exact=True``, which uses the batched Newton fit.
    """
    idx = np.asarray(idx, dtype=np.intp)
    if exact:
        W, _ = batched_logreg(Ztr, ytr, idx[None, :])
        return batched_scores(Zte, idx[None, :], W)[0]
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=500, random_state=0).fit(Ztr[:, idx], ytr)
    return clf.decision_function(Zte[:, idx])


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC of one score vector (NaN if only one class is present)."""
    return float(batched_auc(np.asarray(score, dtype=float)[None, :], y)[0])


def zscore(X: np.ndarray) -> np.ndarray:
    """Column-wise z-score used for every classifier in the project."""
    return _zscore(X)


# ---------------------------------------------------------------------------
# Variance decomposition
# ---------------------------------------------------------------------------

def two_way_components(M: np.ndarray) -> Dict[str, float]:
    """Variance components of a crossed panels x test-draws AUC matrix.

    M[p, r] = AUC of panel p on test draw r (one observation per cell).
    Method-of-moments estimates for a two-way random-effects layout:
      panel    -- between-panel variance (what selection / seed changes)
      test     -- between-draw variance shared by all panels (test-set noise)
      residual -- panel-by-draw interaction (test-set noise that reorders panels)
    Negative estimates are truncated at zero.
    """
    M = np.asarray(M, dtype=float)
    P, R = M.shape
    grand = M.mean()
    mp, mr = M.mean(1), M.mean(0)
    ms_p = R * ((mp - grand) ** 2).sum() / max(P - 1, 1)
    ms_r = P * ((mr - grand) ** 2).sum() / max(R - 1, 1)
    resid = M - mp[:, None] - mr[None, :] + grand
    ms_e = (resid ** 2).sum() / max((P - 1) * (R - 1), 1)
    v_p = max((ms_p - ms_e) / R, 0.0)
    v_r = max((ms_r - ms_e) / P, 0.0)
    v_e = max(ms_e, 0.0)
    tot = v_p + v_r + v_e
    return {"panel": v_p, "test": v_r, "residual": v_e, "total": tot,
            "share_panel": v_p / tot if tot else float("nan"),
            "share_test": v_r / tot if tot else float("nan"),
            "share_residual": v_e / tot if tot else float("nan")}


def variance_shares(values: np.ndarray, factors: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Main-effect share of variance (eta squared) for each factor.

    ``values`` is a flat response vector; ``factors`` maps a factor name to an
    array of level labels of the same length. For a balanced (fully crossed)
    design the main-effect sums of squares are orthogonal and 'interaction'
    holds whatever they do not explain.
    """
    v = np.asarray(values, dtype=float)
    grand = v.mean()
    ss_tot = float(((v - grand) ** 2).sum())
    out: Dict[str, float] = {}
    explained = 0.0
    for name, lev in factors.items():
        lev = np.asarray(lev)
        ss = 0.0
        for u in np.unique(lev):
            m = lev == u
            ss += m.sum() * (v[m].mean() - grand) ** 2
        out[name] = ss / ss_tot if ss_tot > 0 else float("nan")
        explained += ss
    out["interaction"] = max(ss_tot - explained, 0.0) / ss_tot if ss_tot > 0 else float("nan")
    out["_ss_total"] = ss_tot
    return out


def stratified_subsample(y: np.ndarray, n_case: int, n_control: int,
                         rng: np.random.Generator, groups: Optional[np.ndarray] = None) -> np.ndarray:
    """Indices of a subsample with fixed class counts, drawn without replacement.

    With ``groups`` (participant IDs) at most one row per participant is used:
    one biopsy is first drawn at random for each participant, then participants
    are subsampled, so the subsample consists of independent individuals.
    """
    y = np.asarray(y)
    pool = np.arange(len(y))
    if groups is not None:
        g = np.asarray(groups)
        perm = rng.permutation(len(y))
        _, first = np.unique(g[perm], return_index=True)
        pool = perm[first]
    case = pool[y[pool] == 1]
    ctrl = pool[y[pool] == 0]
    if len(case) < n_case or len(ctrl) < n_control:
        raise ValueError(f"cannot draw {n_case}/{n_control} from {len(case)}/{len(ctrl)} available")
    return np.concatenate([rng.choice(case, n_case, replace=False),
                           rng.choice(ctrl, n_control, replace=False)])


# ---------------------------------------------------------------------------
# Participants: identification and clustered inference
# ---------------------------------------------------------------------------

_STOP = {
    "pre", "post", "male", "female", "men", "women", "old", "young", "older", "younger",
    "aged", "elderly", "untrained", "trained", "baseline", "vastus", "lateralis", "muscle",
    "skeletal", "biopsy", "rep", "replicate", "exercise", "resistance", "training", "rest",
    "resting", "human", "subject", "participant", "patient", "sample", "t1", "t2", "t3", "t4",
    "m", "f", "o", "y", "and", "the", "of", "h", "4h", "hr", "hrs",
}
_KEYED = re.compile(
    r"(?:subject|participant|patient|individual|donor|volunteer)\s*(?:id|no\.?|number|#)?\s*[:=#_\- ]\s*([a-z0-9]+)",
    re.I)
_TITLE = re.compile(r"!Sample_title:\s*(.*?)(?=\s;\s!Sample_|$)", re.S)


def sample_title(meta: str) -> str:
    """The !Sample_title field of a joined metadata string (or the whole string)."""
    m = _TITLE.search(meta)
    return m.group(1).strip() if m else meta


def parse_participants(meta: Sequence[str], y: np.ndarray, subject_regex: Optional[str] = None,
                       max_per_participant: int = 4):
    """Assign a participant ID to each sample from its GEO metadata.

    Order of attempts: (1) ``subject_regex`` (first capture group), (2) a keyed
    field such as 'subject: 12' / 'patient id: A3', (3) the sample title with
    condition words removed. The result is accepted only if it is plausible:
    some participant has more than one sample, none has more than
    ``max_per_participant``, and labels never disagree within a participant.

    Returns (ids or None, diagnostics dict).
    """
    y = np.asarray(y)

    def check(ids, how):
        ids = np.asarray(ids, dtype=object)
        diag = {"method": how, "n_samples": int(len(ids))}
        if any(i is None or i == "" for i in ids):
            diag["reject"] = "no ID found for some samples"
            return None, diag
        uniq, counts = np.unique(ids.astype(str), return_counts=True)
        diag.update(n_participants=int(len(uniq)), max_per=int(counts.max()),
                    per_participant={int(c): int((counts == c).sum()) for c in np.unique(counts)})
        if len(uniq) == len(ids):
            diag["reject"] = "every sample got a distinct ID (no repeated participant)"
            return None, diag
        if counts.max() > max_per_participant:
            diag["reject"] = f"a participant has {int(counts.max())} samples (> {max_per_participant})"
            return None, diag
        for u in uniq:
            if len(np.unique(y[ids.astype(str) == u])) > 1:
                diag["reject"] = f"labels disagree within participant {u!r}"
                return None, diag
        return ids.astype(str), diag

    attempts = []
    if subject_regex:
        rx = re.compile(subject_regex, re.I)
        ids = [(m.group(1) if (m := rx.search(s)) else None) for s in meta]
        got, d = check(ids, f"regex {subject_regex!r}")
        attempts.append(d)
        return got, {"attempts": attempts}
    ids = [(m.group(1).lower() if (m := _KEYED.search(s)) else None) for s in meta]
    got, d = check(ids, "keyed field (subject/participant/patient ...)")
    attempts.append(d)
    if got is not None:
        return got, {"attempts": attempts}
    ids = []
    for s in meta:
        toks = [t for t in re.split(r"[^A-Za-z0-9]+", sample_title(s).lower()) if t]
        rest = [t for t in toks if t not in _STOP]
        ids.append("_".join(rest) if rest and any(ch.isdigit() for ch in "".join(rest)) else None)
    got, d = check(ids, "sample title with condition words removed")
    attempts.append(d)
    return got, {"attempts": attempts}


def parse_timepoints(meta: Sequence[str], timepoint_regex: Optional[str] = None):
    """Time point / training state of each sample, or None if not recognisable."""
    pats = [timepoint_regex] if timepoint_regex else [
        r"(?<![a-z0-9])(t[1-4])(?![0-9])",
        r"(?<![a-z])(untrained|trained)(?![a-z])",
        r"(baseline|post[\- ]?training)",
        r"(?<![0-9])(1st|36th)(?![a-z])",
    ]
    for pat in pats:
        rx = re.compile(pat, re.I)
        out = [(m.group(1).lower() if (m := rx.search(s)) else None) for s in meta]
        if all(o is not None for o in out) and len(set(out)) > 1:
            return np.asarray(out, dtype=str), pat
    return None, None


def infer_pairs_by_correlation(X: np.ndarray, y: np.ndarray, top_genes: int = 3000):
    """Data-driven fallback: pair repeated biopsies by expression similarity.

    Two biopsies of one person share genotype-driven expression, so after
    removing class means they are each other's nearest neighbour. Samples that
    are mutual best matches within the same class are paired; the rest stay
    single. Returns (ids, margin) where margin[i] is best minus second-best
    correlation (small margins mean an uncertain pairing).
    """
    X = _impute_cols(np.asarray(X, dtype=float))
    y = np.asarray(y)
    R = X.copy()
    for c in np.unique(y):
        R[y == c] -= R[y == c].mean(0)
    var = R.var(0)
    keep = np.argsort(var)[::-1][:min(top_genes, R.shape[1])]
    Cm = np.corrcoef(R[:, keep])
    np.fill_diagonal(Cm, -np.inf)
    Cm[y[:, None] != y[None, :]] = -np.inf
    order = np.argsort(Cm, axis=1)[:, ::-1]
    best = order[:, 0]
    margin = Cm[np.arange(len(y)), best] - Cm[np.arange(len(y)), order[:, 1]]
    ids = np.array([f"single_{i}" for i in range(len(y))], dtype=object)
    for i in range(len(y)):
        j = int(best[i])
        if best[j] == i and i < j:
            ids[i] = ids[j] = f"pair_{i}_{j}"
    return ids.astype(str), margin


def cluster_bootstrap_auc(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                          n_boot: int = 2000, seed: int = 0):
    """AUC with a percentile 95% CI from resampling PARTICIPANTS, not samples."""
    y, score, groups = np.asarray(y), np.asarray(score, dtype=float), np.asarray(groups)
    uniq = np.unique(groups)
    members = [np.where(groups == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(auc(y[idx], score[idx]))
    obs = auc(y, score)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return obs, float(lo), float(hi)


def sample_bootstrap_auc(y: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Ordinary sample-level bootstrap (for side-by-side comparison)."""
    return cluster_bootstrap_auc(y, score, np.arange(len(y)), n_boot=n_boot, seed=seed)


def cluster_permutation_p(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                          n_perm: int = 2000, seed: int = 0) -> float:
    """One-sided permutation p with labels shuffled between participants."""
    y, score, groups = np.asarray(y), np.asarray(score, dtype=float), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    lab = np.array([y[groups == u][0] for u in uniq])
    obs = auc(y, score)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        if auc(rng.permutation(lab)[inv], score) >= obs:
            ge += 1
    return (1.0 + ge) / (n_perm + 1.0)


def participant_mean(y: np.ndarray, score: np.ndarray, groups: np.ndarray):
    """Collapse to one row per participant by averaging the decision score."""
    y, score, groups = np.asarray(y), np.asarray(score, dtype=float), np.asarray(groups)
    uniq = np.unique(groups)
    return (np.array([y[groups == u][0] for u in uniq]),
            np.array([score[groups == u].mean() for u in uniq]), uniq)


# ---------------------------------------------------------------------------
# Small helpers shared by the example scripts
# ---------------------------------------------------------------------------

def load_from_spec(spec: str, destdir: str = "./geo_cache", gene_map: bool = True) -> Cohort:
    """Load a cohort from a 'GSE|case,...|control,...[|matrix_path]' spec."""
    s = parse_cohort_spec(spec)
    co = load_cohort(s["gse"], s["case"], s["control"], destdir=destdir,
                     matrix_path=s["matrix"], gene_map=gene_map)
    print(f"  {co.name}: {co.ds.n_samples} samples x {co.ds.n_genes} genes "
          f"({int(co.ds.y.sum())} case / {int((co.ds.y == 0).sum())} control)")
    return co


def resolve_participants(cohort: Cohort, subject_regex: Optional[str] = None,
                         map_csv: Optional[str] = None, infer_pairs: bool = False,
                         verbose: bool = True):
    """Participant IDs for a cohort: mapping file > regex > metadata > inferred pairs.

    ``map_csv`` has a header and columns sample,participant[,timepoint].
    Returns (ids or None, description string).
    """
    y = cohort.ds.y
    if map_csv:
        import csv
        with open(map_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        look = {r["sample"].strip(): r["participant"].strip() for r in rows}
        missing = [s for s in cohort.sample_ids if s not in look]
        if missing:
            raise KeyError(f"{len(missing)} sample(s) missing from {map_csv}, e.g. {missing[:3]}")
        return np.array([look[s] for s in cohort.sample_ids], dtype=str), f"mapping file {map_csv}"
    ids, diag = parse_participants(cohort.meta, y, subject_regex=subject_regex)
    if verbose:
        for a in diag["attempts"]:
            status = "REJECTED: " + a["reject"] if "reject" in a else "accepted"
            extra = (f" ({a.get('n_participants', '?')} participants, "
                     f"arrays per participant {a.get('per_participant', '?')})"
                     if "n_participants" in a else "")
            print(f"    participant detection via {a['method']}: {status}{extra}")
    if ids is not None:
        if verbose:
            shown = 0
            for u in np.unique(ids):
                m = np.where(ids == u)[0]
                if len(m) > 1 and shown < 3:
                    print(f"      e.g. participant {str(u)!r}: " + " | ".join(sample_title(cohort.meta[i]) for i in m))
                    shown += 1
        return ids, diag["attempts"][-1]["method"]
    if infer_pairs:
        ids, margin = infer_pairs_by_correlation(cohort.ds.X, y)
        n_pair = sum(1 for u in np.unique(ids) if u.startswith("pair_"))
        if verbose:
            print(f"    participants INFERRED from expression similarity: {n_pair} pairs, "
                  f"{len(np.unique(ids)) - n_pair} singles; median match margin "
                  f"{float(np.median(margin)):.3f}")
        return ids, "inferred from expression similarity (mutual best match)"
    return None, "not identified"


def gene_index(names: Sequence[str], genes: Sequence[str]) -> List[int]:
    """Positions of ``genes`` in ``names`` (KeyError lists the missing ones)."""
    pos = {g: i for i, g in enumerate(names)}
    missing = [g for g in genes if g not in pos]
    if missing:
        raise KeyError(f"gene(s) not in candidate pool: {missing}")
    return [pos[g] for g in genes]
