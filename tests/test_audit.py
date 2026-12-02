"""Offline tests for the audit utilities (no network, no GPU)."""

import gzip

import numpy as np

from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_bruteforce
from sarcopenia_qaoa.data import ExpressionDataset
from sarcopenia_qaoa.qubo import QUBO


def _cohort(seed, n=40, ng=30, ninf=5, shift=1.2):
    rng = np.random.default_rng(seed)
    y = np.array([1] * (n // 2) + [0] * (n - n // 2))
    X = rng.standard_normal((n, ng))
    X[:, :ninf] += shift * y[:, None]
    return ExpressionDataset(X=X, y=y, gene_names=[f"G{i}" for i in range(ng)])


def test_exact_minimum_matches_bruteforce():
    rng = np.random.default_rng(0)
    for n in (9, 12):
        Q = np.triu(rng.standard_normal((n, n)))
        qubo = QUBO(Q=Q, offset=0.7)
        xb, eb = solve_bruteforce(qubo)
        xm, em = audit.exact_qubo_minimum(qubo, chunk_bytes=4096)
        assert abs(eb - em) < 1e-9
        assert abs(qubo.energy(xm) - em) < 1e-9


def test_energies_match_qubo_energy():
    rng = np.random.default_rng(1)
    n = 10
    qubo = QUBO(Q=np.triu(rng.standard_normal((n, n))), offset=-0.3)
    combos = audit.enumerate_panels(n, 4)
    assert len(combos) == 210
    e = audit.qubo_energies(qubo, combos, chunk=64)
    for i in (0, 57, 209):
        x = np.zeros(n)
        x[combos[i]] = 1
        assert abs(e[i] - qubo.energy(x)) < 1e-9
    masks = audit.panel_masks(combos)
    assert len(np.unique(masks)) == len(combos)


def test_batched_logreg_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    a, b = _cohort(1, n=22), _cohort(2, n=54)
    Ztr, Zte = audit.zscore(a.X), audit.zscore(b.X)
    combos = audit.enumerate_panels(12, 5)[::7]
    W, ok = audit.batched_logreg(Ztr, a.y, combos)
    assert ok.all()
    got = audit.batched_auc(audit.batched_scores(Zte, combos, W), b.y)
    for i in range(0, len(combos), 9):
        c = combos[i].astype(int)
        clf = LogisticRegression(max_iter=5000, tol=1e-10).fit(Ztr[:, c], a.y)
        ref = roc_auc_score(b.y, clf.decision_function(Zte[:, c]))
        assert abs(ref - got[i]) < 1e-6
        assert np.allclose(clf.coef_.ravel(), W[i, :-1], atol=1e-4)


def test_batched_logreg_handles_separable_data():
    rng = np.random.default_rng(3)
    y = np.array([1] * 11 + [0] * 11)
    X = rng.standard_normal((22, 6)) + 6.0 * y[:, None]     # perfectly separable
    W, ok = audit.batched_logreg(audit.zscore(X), y, audit.enumerate_panels(6, 3))
    assert ok.all() and np.isfinite(W).all()


def test_landscape_runs_and_finds_signal():
    a, b = _cohort(4, n=22), _cohort(5, n=54)
    Ztr, Zte = audit.zscore(a.X[:, :12]), audit.zscore(b.X[:, :12])
    combos = audit.enumerate_panels(12, 4)
    tr, te, bad = audit.landscape(Ztr, a.y, [(Zte, b.y)], combos, chunk=100)
    assert bad == 0 and len(te[0]) == len(combos)
    informative = np.array([set(c) <= {0, 1, 2, 3, 4} for c in combos])
    assert te[0][informative].mean() > te[0][~informative].mean()


def test_two_way_components_recover_structure():
    rng = np.random.default_rng(6)
    P, R = 20, 400
    M = 0.8 + 0.02 * rng.standard_normal(P)[:, None] + 0.10 * rng.standard_normal(R)[None, :] \
        + 0.03 * rng.standard_normal((P, R))
    vc = audit.two_way_components(M)
    assert vc["share_test"] > 0.8
    assert abs(np.sqrt(vc["test"]) - 0.10) < 0.02
    assert abs(np.sqrt(vc["panel"]) - 0.02) < 0.012


def test_variance_shares_balanced_design():
    a = np.repeat(np.arange(3), 8)
    b = np.tile(np.repeat(np.arange(2), 4), 3)
    v = 2.0 * a + 0.0 * b + np.tile([0.1, -0.1, 0.1, -0.1], 6)
    sh = audit.variance_shares(v, {"a": a, "b": b})
    assert sh["a"] > 0.95 and sh["b"] < 1e-9


def _fake_matrix(path, titles, X, probes):
    gsm = [f"GSM{1000 + i}" for i in range(len(titles))]
    lines = ['!Series_title\t"fake"', '!Series_platform_id\t"GPLFAKE"',
             "!Sample_title\t" + "\t".join(f'"{t}"' for t in titles),
             "!Sample_geo_accession\t" + "\t".join(f'"{g}"' for g in gsm),
             "!Sample_characteristics_ch1\t" + "\t".join('"tissue: vastus lateralis"' for _ in titles),
             "!series_matrix_table_begin",
             '"ID_REF"\t' + "\t".join(f'"{g}"' for g in gsm)]
    for j, pr in enumerate(probes):
        lines.append(f'"{pr}"\t' + "\t".join(f"{v:.4f}" for v in X[:, j]))
    lines.append("!series_matrix_table_end")
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")


def _paired_titles():
    titles, subj, y = [], [], []
    for s in range(12):
        grp, lab = ("Old", 1) if s < 5 else ("Young", 0)
        sex = "Male" if s % 2 else "Female"
        for tp in ("T1", "T3"):
            titles.append(f"{tp}_Pre_{sex}_{grp}_S{s:02d}")
            subj.append(s)
            y.append(lab)
        titles.append(f"T2_Post_{sex}_{grp}_S{s:02d}")       # excluded by the label match
    return titles, subj, y


def test_load_cohort_and_participant_parsing(tmp_path):
    titles, _, _ = _paired_titles()
    rng = np.random.default_rng(7)
    X = rng.standard_normal((len(titles), 15))
    path = str(tmp_path / "GSEFAKE_series_matrix.txt.gz")
    _fake_matrix(path, titles, X, [f"G{i}" for i in range(15)])
    co = audit.load_cohort("GSEFAKE", ["Pre_Male_Old", "Pre_Female_Old"],
                           ["Pre_Male_Young", "Pre_Female_Young"], matrix_path=path, gene_map=False)
    assert co.ds.n_samples == 24 and int(co.ds.y.sum()) == 10
    ids, diag = audit.parse_participants(co.meta, co.ds.y)
    assert ids is not None and len(np.unique(ids)) == 12
    tps, pat = audit.parse_timepoints(co.meta)
    assert set(tps) == {"t1", "t3"}
    ids2, _ = audit.parse_participants(co.meta, co.ds.y, subject_regex=r"_(S\d+)")
    assert len(np.unique(ids2)) == 12


def test_participant_parsing_rejects_implausible():
    meta = [f"!Sample_title: Old muscle {i}" for i in range(6)]
    ids, diag = audit.parse_participants(meta, np.array([1, 1, 1, 0, 0, 0]))
    assert ids is None and "reject" in diag["attempts"][-1]


def test_cluster_bootstrap_is_wider_for_duplicated_samples():
    rng = np.random.default_rng(8)
    y1 = np.array([1] * 12 + [0] * 16)
    s1 = rng.standard_normal(28) + 1.0 * y1
    y = np.repeat(y1, 2)
    s = np.repeat(s1, 2) + 0.05 * rng.standard_normal(56)     # two near-identical biopsies
    g = np.repeat(np.arange(28), 2)
    _, lo_s, hi_s = audit.sample_bootstrap_auc(y, s, n_boot=600, seed=1)
    _, lo_c, hi_c = audit.cluster_bootstrap_auc(y, s, g, n_boot=600, seed=1)
    assert (hi_c - lo_c) > (hi_s - lo_s)
    p = audit.cluster_permutation_p(y, s, g, n_perm=300, seed=1)
    assert 0 < p <= 1
    yp, sp, _ = audit.participant_mean(y, s, g)
    assert len(yp) == 28


def test_infer_pairs_recovers_planted_pairs():
    rng = np.random.default_rng(9)
    person = rng.standard_normal((14, 400))
    X = np.repeat(person, 2, axis=0) + 0.3 * rng.standard_normal((28, 400))
    y = np.repeat(np.array([1] * 6 + [0] * 8), 2)
    ids, margin = audit.infer_pairs_by_correlation(X, y)
    truth = np.repeat(np.arange(14), 2)
    for t in range(14):
        assert len(set(ids[truth == t])) == 1
    assert len(np.unique(ids)) == 14


def test_stratified_subsample_respects_groups():
    y = np.repeat(np.array([1] * 12 + [0] * 16), 2)
    g = np.repeat(np.arange(28), 2)
    rng = np.random.default_rng(10)
    idx = audit.stratified_subsample(y, 10, 10, rng, groups=g)
    assert len(idx) == 20 and len(np.unique(g[idx])) == 20
    assert int(y[idx].sum()) == 10
