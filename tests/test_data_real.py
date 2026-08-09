"""Offline tests for the real-data loaders' pure transforms (no network)."""

import os
import tempfile

import numpy as np

from sarcopenia_qaoa.data_real import (
    collapse_probes_to_genes, labels_from_metadata, build_expression_dataset,
    load_gwas_prior,
)
from sarcopenia_qaoa import (
    preprocess, prescreen_features, relevance_vector, redundancy_matrix,
    build_mrmr_qubo, solve_qaoa,
)


def test_collapse_keeps_highest_variance_probe():
    # gene A has 2 probes; probe A2 has higher variance and should be kept.
    X = np.array([
        [1.0, 5.0, 2.0, 9.0],
        [1.1, 0.0, 2.1, 9.1],
        [0.9, 9.0, 1.9, 8.9],
    ])
    probe_ids = ["A1", "A2", "B1", "JUNK"]
    probe2gene = {"A1": "A", "A2": "A", "B1": "B", "JUNK": "---"}
    Xg, genes = collapse_probes_to_genes(X, probe_ids, probe2gene, method="variance")
    assert genes == ["A", "B"]
    # A column should equal the A2 probe (higher variance)
    assert np.allclose(Xg[:, 0], X[:, 1])
    assert np.allclose(Xg[:, 1], X[:, 2])


def test_labels_from_metadata_matches_and_drops():
    ids = ["s1", "s2", "s3", "s4"]
    meta = [
        "characteristics: age: young adult",
        "characteristics: age: senior (old)",
        "characteristics: age: young",
        "characteristics: tissue: muscle",   # neither -> dropped
    ]
    kept, y = labels_from_metadata(ids, meta, case_values=["senior", "old"],
                                   control_values=["young"])
    assert list(kept) == [0, 1, 2]
    assert list(y) == [0, 1, 0]


def test_build_dataset_flows_through_pipeline():
    rng = np.random.default_rng(0)
    n_samples, n_probes = 40, 30
    X = rng.standard_normal((n_samples, n_probes))
    # inject signal into a couple of probes for the "case" group later
    probe_ids = [f"p{i}" for i in range(n_probes)]
    # map every 1-2 probes to a gene
    probe2gene = {f"p{i}": f"GENE{i // 2}" for i in range(n_probes)}
    sample_ids = [f"s{i}" for i in range(n_samples)]
    meta = ["group: case" if i % 2 == 0 else "group: control" for i in range(n_samples)]
    # add signal to probe 0/1 for cases
    for i in range(n_samples):
        if i % 2 == 0:
            X[i, 0] += 2.0
    ds = build_expression_dataset(
        X, probe_ids, probe2gene, sample_ids, meta,
        case_values=["case"], control_values=["control"],
    )
    assert ds.n_samples == 40
    assert ds.n_genes == 15
    assert set(np.unique(ds.y)) == {0, 1}
    # full pipeline wiring: preprocess -> prescreen -> QUBO -> QAOA (numpy)
    ds = preprocess(ds)
    ds = prescreen_features(ds, n_keep=8)
    rel = relevance_vector(ds.X, ds.y, seed=0)
    red = redundancy_matrix(ds.X)
    qubo = build_mrmr_qubo(rel, red, k=3)
    r = solve_qaoa(qubo, p=2, n_restarts=3, seed=0, backend="numpy")
    assert r.x.shape[0] == ds.n_genes


def test_parse_series_matrix_and_load(tmp_path=None):
    import gzip, os, tempfile
    from sarcopenia_qaoa.data_real import parse_series_matrix, load_geo_series
    content = (
        '!Series_title\t"demo"\n'
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\n'
        '!Sample_title\t"y1"\t"o1"\t"y2"\t"o2"\n'
        '!Sample_characteristics_ch1\t"age: young"\t"age: old"\t"age: young"\t"age: old"\n'
        '!series_matrix_table_begin\n'
        '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\n'
        '"probeA"\t1.0\t5.0\t1.1\t5.2\n'
        '"probeB"\t2.0\t2.1\t1.9\t2.2\n'
        '"probeC"\t0.5\t0.4\t0.6\t0.5\n'
        '!series_matrix_table_end\n'
    )
    d = tempfile.mkdtemp()
    path = os.path.join(d, "GSE_demo_series_matrix.txt.gz")
    with gzip.open(path, "wt") as f:
        f.write(content)

    X, probes, samples, meta = parse_series_matrix(path)
    assert X.shape == (4, 3)
    assert probes == ["probeA", "probeB", "probeC"]
    assert "young" in meta[0] and "old" in meta[1]

    ds = load_geo_series(matrix_path=path, case_values=["old"], control_values=["young"])
    assert ds.n_samples == 4 and ds.n_genes == 3
    assert list(ds.y) == [0, 1, 0, 1]
    assert ds.gene_names == ["probeA", "probeB", "probeC"]  # probe-level features


def test_gpl_annotation_and_platform_detect():
    import gzip, os, tempfile
    from sarcopenia_qaoa.data_real import (
        parse_gpl_annotation, series_platform_id, _geo_stub, gpl_annotation_url,
    )
    assert _geo_stub("GSE1428") == "GSE1nnn"
    assert _geo_stub("GPL96") == "GPLnnn"
    assert "GPL96/annot/GPL96.annot.gz" in gpl_annotation_url("GPL96")

    d = tempfile.mkdtemp()
    # GPL annotation with a platform table
    gpl = os.path.join(d, "GPL96.annot.gz")
    with gzip.open(gpl, "wt") as f:
        f.write(
            "^PLATFORM = GPL96\n!Platform_title = demo\n"
            "!platform_table_begin\n"
            "ID\tGene symbol\tGene title\n"
            "203991_s_at\tKPNA1\tkaryopherin alpha 1\n"
            "205453_at\tHOXB2\thomeobox B2\n"
            "!platform_table_end\n"
        )
    p2g = parse_gpl_annotation(gpl)
    assert p2g["203991_s_at"] == "KPNA1" and p2g["205453_at"] == "HOXB2"

    # series matrix carrying a platform id
    sm = os.path.join(d, "GSE_demo_series_matrix.txt.gz")
    with gzip.open(sm, "wt") as f:
        f.write(
            '!Series_platform_id\t"GPL96"\n'
            '!Sample_geo_accession\t"GSM1"\t"GSM2"\n'
            '!series_matrix_table_begin\n'
            '"ID_REF"\t"GSM1"\t"GSM2"\n'
            '"203991_s_at"\t1.0\t2.0\n'
            '!series_matrix_table_end\n'
        )
    assert series_platform_id(sm) == "GPL96"


def test_gwas_prior_alignment():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prior.tsv")
        with open(path, "w") as f:
            f.write("gene\tscore\nACTN3\t10\nMSTN\t5\nUNSEEN\t99\n")
        prior = load_gwas_prior(path, ["ACTN3", "MSTN", "IGF1"])
        assert np.isclose(prior[0], 1.0)     # ACTN3 max -> 1.0
        assert np.isclose(prior[1], 0.5)     # MSTN 5/10
        assert np.isclose(prior[2], 0.0)     # IGF1 absent -> 0


if __name__ == "__main__":
    test_collapse_keeps_highest_variance_probe()
    test_labels_from_metadata_matches_and_drops()
    test_build_dataset_flows_through_pipeline()
    test_gwas_prior_alignment()
    print("data_real tests passed")
