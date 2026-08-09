"""Offline tests for the RNA-seq matrix loader and GEO age-label parser."""

import os
import tempfile

import numpy as np

from sarcopenia_qaoa.data_real import (
    _read_expression_table, load_rnaseq_matrix, geo_age_labels,
)


def _write_tsv():
    genes = ["HOXB2", "FZD1", "NDN", "CLEC1B", "DUP", "DUP"]
    samples = ["S1", "S2", "S3", "S4"]
    X = np.array([[5, 6, 1, 2], [7, 8, 2, 1], [1, 1, 9, 8],
                  [2, 3, 1, 1], [0, 0, 0, 0], [3, 3, 3, 3]], dtype=float)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "expr.tsv")
    with open(p, "w") as fh:
        fh.write("gene\t" + "\t".join(samples) + "\n")
        for g, row in zip(genes, X):
            fh.write(g + "\t" + "\t".join(str(v) for v in row) + "\n")
    return p


def test_read_and_load_tsv():
    p = _write_tsv()
    genes, samples, X = _read_expression_table(p)
    assert len(genes) == 6 and len(samples) == 4
    ds = load_rnaseq_matrix(p, case_ids=["S1", "S2"], control_ids=["S3", "S4"])
    assert ds.n_samples == 4
    assert ds.gene_names.count("DUP") == 1          # duplicate symbols collapsed
    assert "HOXB2" in ds.gene_names
    assert ds.y.tolist() == [1, 1, 0, 0]


def test_load_gct_with_labels_dict():
    genes = ["HOXB2", "FZD1", "NDN"]
    samples = ["S1", "S2", "S3", "S4"]
    X = np.array([[5, 6, 1, 2], [7, 8, 2, 1], [1, 1, 9, 8]], dtype=float)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "expr.gct")
    with open(p, "w") as fh:
        fh.write("#1.2\n")
        fh.write(f"{len(genes)}\t{len(samples)}\n")
        fh.write("Name\tDescription\t" + "\t".join(samples) + "\n")
        for i, (g, row) in enumerate(zip(genes, X)):
            fh.write(f"ENSG{i}\t{g}\t" + "\t".join(str(v) for v in row) + "\n")
    ds = load_rnaseq_matrix(p, labels={"S1": 1, "S2": 1, "S3": 0, "S4": 0})
    assert ds.n_samples == 4 and "HOXB2" in ds.gene_names


def test_geo_age_labels_anchors_to_age_field():
    mm = ('!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\n'
          '!Sample_characteristics_ch1\t"age: 72"\t"age: 25"\t"age: 50"\n'
          '!series_matrix_table_begin\n'
          '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\n'
          '"probe1"\t1.0\t2.0\t3.0\n'
          '!series_matrix_table_end\n')
    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.txt")
    open(p, "w").write(mm)
    lab = geo_age_labels(p, old_min=65, young_max=35)
    # must NOT be fooled by the "1" in "characteristics_ch1"
    assert lab == {"GSM1": 1, "GSM2": 0}


if __name__ == "__main__":
    test_read_and_load_tsv()
    test_load_gct_with_labels_dict()
    test_geo_age_labels_anchors_to_age_field()
    print("rnaseq tests passed")
