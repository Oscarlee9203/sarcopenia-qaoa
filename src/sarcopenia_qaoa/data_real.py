"""
Real-data loaders: GEO case/control transcriptomes, GTEx skeletal muscle, and
UK Biobank GWAS priors — all returning the same ``ExpressionDataset`` the rest
of the pipeline consumes (proposal section 4). Preprocessing, QUBO construction,
and QAOA/RQAOA are unchanged; only the data source differs.

Network downloads (GEO via ``GEOparse``, GTEx from its portal) require internet
and the optional deps ``GEOparse`` and ``pandas``; imports are done inside the
functions so the core package still works without them. The data-shaping logic
is factored into pure functions (``build_expression_dataset`` and helpers) that
are unit-tested offline.

Typical use with the pipeline:

    from sarcopenia_qaoa import run_pipeline, PipelineConfig
    from sarcopenia_qaoa.data_real import load_geo_series, load_gwas_prior

    def loader():
        ds = load_geo_series(
            "GSE1428",                       # aged vs young human skeletal muscle
            label_key="age",                # characteristic to read
            case_values=["senior", "old"],  # substrings -> label 1 (sarcopenia/aged)
            control_values=["young"],        # substrings -> label 0
        )
        prior = load_gwas_prior("ukb_grip_gene_scores.tsv", ds.gene_names)
        ds.gwas_prior = prior
        return ds

    run_pipeline(PipelineConfig(dataset_loader=loader, n_prescreen=24, k=8,
                                qaoa_backend="cudaq", use_rqaoa=True))
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .data import ExpressionDataset


# ----------------------------------------------------------------------------
# Pure, testable core transforms (no network, no GEOparse)
# ----------------------------------------------------------------------------

def collapse_probes_to_genes(X_probes: np.ndarray, probe_ids: Sequence,
                             probe2gene: Dict, method: str = "variance"):
    """Collapse a (samples x probes) matrix to (samples x genes).

    Multiple probes can map to one gene; keep the highest-variance probe per
    gene (method="variance") or average them (method="mean"). Probes with no
    gene mapping (or empty/`---`) are dropped.

    Returns (X_genes, gene_names).
    """
    X_probes = np.asarray(X_probes, dtype=float)
    gene_to_cols: Dict[str, List[int]] = {}
    for c, pid in enumerate(probe_ids):
        g = probe2gene.get(pid)
        if g is None:
            continue
        g = str(g).strip()
        if g == "" or g in ("---", "NA", "nan"):
            continue
        # Some annotations pack several genes as "A /// B"; take the first.
        g = g.split("///")[0].split("/")[0].strip()
        if g:
            gene_to_cols.setdefault(g, []).append(c)

    genes = sorted(gene_to_cols)
    cols = []
    if method == "variance":
        variances = X_probes.var(axis=0)
        for g in genes:
            gc = gene_to_cols[g]
            cols.append(gc[int(np.argmax(variances[gc]))])
        X_genes = X_probes[:, cols]
    elif method == "mean":
        X_genes = np.column_stack([X_probes[:, gene_to_cols[g]].mean(axis=1) for g in genes])
    else:  # pragma: no cover
        raise ValueError(f"unknown collapse method {method!r}")
    return X_genes, genes


def labels_from_metadata(sample_ids: Sequence, meta_strings: Sequence[str],
                         case_values: Sequence[str], control_values: Sequence[str]):
    """Assign 0/1 labels from free-text sample characteristics.

    A sample is label 1 if any ``case_values`` substring occurs in its metadata
    string, label 0 if any ``control_values`` substring occurs, otherwise it is
    dropped. Matching is case-insensitive. Returns (kept_index, y).
    """
    case = [c.lower() for c in case_values]
    ctrl = [c.lower() for c in control_values]
    kept, y = [], []
    for i, blob in enumerate(meta_strings):
        s = str(blob).lower()
        if any(c in s for c in case):
            kept.append(i); y.append(1)
        elif any(c in s for c in ctrl):
            kept.append(i); y.append(0)
    return np.array(kept, dtype=int), np.array(y, dtype=int)


def build_expression_dataset(
    X_probes: np.ndarray,
    probe_ids: Sequence,
    probe2gene: Dict,
    sample_ids: Sequence,
    meta_strings: Sequence[str],
    case_values: Sequence[str],
    control_values: Sequence[str],
    gwas_prior_map: Optional[Dict[str, float]] = None,
    log_transform: bool = False,
    collapse: str = "variance",
) -> ExpressionDataset:
    """Assemble an ``ExpressionDataset`` from a probe-level matrix + metadata.

    This is the network-free core shared by all GEO loaders. ``X_probes`` is
    (samples x probes); ``probe2gene`` maps probe id -> gene symbol; each sample
    has a free-text metadata string used for labeling.
    """
    X_probes = np.asarray(X_probes, dtype=float)
    if log_transform:
        X_probes = np.log2(np.clip(X_probes, a_min=0, a_max=None) + 1.0)

    kept, y = labels_from_metadata(sample_ids, meta_strings, case_values, control_values)
    if len(kept) == 0:
        raise ValueError(
            "No samples matched case/control values — inspect the characteristics "
            "and adjust case_values/control_values."
        )
    Xk = X_probes[kept, :]
    if probe2gene is None:
        # Probe-level features (no platform annotation needed): use probe IDs as
        # feature names directly. Gene mapping can be added later for biology.
        X_genes, gene_names = Xk, [str(p) for p in probe_ids]
    else:
        X_genes, gene_names = collapse_probes_to_genes(Xk, probe_ids, probe2gene, method=collapse)

    gwas_prior = None
    if gwas_prior_map:
        gwas_prior = np.array([float(gwas_prior_map.get(g, 0.0)) for g in gene_names])
        if gwas_prior.max() > 0:
            gwas_prior = gwas_prior / gwas_prior.max()

    return ExpressionDataset(
        X=X_genes, y=y, gene_names=list(gene_names),
        informative=np.array([], dtype=int), redundant=np.array([], dtype=int),
        gwas_prior=gwas_prior,
    )


# ----------------------------------------------------------------------------
# GEO loaders — direct HTTPS download of the series matrix + own parser.
# This avoids GEOparse's FTP-based downloader (which fails in many locked-down
# containers) and the separate platform-annotation download. Works at the probe
# level with only ONE small file; gene mapping is optional (see gpl mapping).
# ----------------------------------------------------------------------------

def _geo_stub(acc: str) -> str:
    """GEO directory stub, e.g. GSE1428 -> GSE1nnn, GPL96 -> GPLnnn."""
    prefix = acc[:3]
    num = acc[3:]
    return prefix + (num[:-3] + "nnn" if len(num) > 3 else "nnn")


def geo_matrix_url(gse_id: str) -> str:
    """HTTPS URL of a GEO series-matrix file (e.g. GSE1428 -> .../GSE1nnn/...)."""
    return (f"https://ftp.ncbi.nlm.nih.gov/geo/series/{_geo_stub(gse_id)}/{gse_id}/"
            f"matrix/{gse_id}_series_matrix.txt.gz")


def _download(url: str, dest: str, timeout: int = 60) -> str:
    """Stream a URL to a local file with clear errors on network block."""
    import os
    import requests

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)
    except Exception as e:
        raise RuntimeError(
            f"Could not download {url}\n  ({type(e).__name__}: {e}).\n"
            "This container may block NCBI. Download the file on a networked "
            "machine and pass the local path instead."
        )
    if os.path.getsize(dest) == 0:
        os.remove(dest)
        raise RuntimeError(f"Downloaded an empty file from {url}")
    return dest


def download_geo_matrix(gse_id: str, destdir: str = "./geo_cache", timeout: int = 60) -> str:
    """Download a GEO series-matrix file over HTTPS and return the local path."""
    import os
    return _download(geo_matrix_url(gse_id),
                     os.path.join(destdir, f"{gse_id}_series_matrix.txt.gz"), timeout)


def gpl_annotation_url(gpl_id: str) -> str:
    """HTTPS URL of a GEO platform annotation file (probe -> gene table)."""
    return (f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{_geo_stub(gpl_id)}/{gpl_id}/"
            f"annot/{gpl_id}.annot.gz")


def series_platform_id(path: str) -> Optional[str]:
    """Read the platform accession (e.g. GPL96) from a series-matrix file."""
    import gzip
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for ln in fh:
            if ln.startswith(("!Series_platform_id", "!Sample_platform_id")):
                toks = [t.strip().strip('"') for t in ln.split("\t")[1:]]
                if toks:
                    return toks[0]
            if ln.startswith("!series_matrix_table_begin"):
                break
    return None


def parse_gpl_annotation(path: str, gene_col_candidates=None) -> Dict[str, str]:
    """Parse a GEO platform annotation (.annot.gz / soft) into probe -> gene."""
    import gzip

    if gene_col_candidates is None:
        gene_col_candidates = ["Gene symbol", "Gene Symbol", "GENE_SYMBOL",
                               "Symbol", "gene_assignment", "GeneSymbol"]
    opener = gzip.open if path.endswith(".gz") else open
    rows, in_table = [], False
    with opener(path, "rt", errors="replace") as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if ln.startswith(("!platform_table_begin", "!platform_data_table_begin")):
                in_table = True; continue
            if ln.startswith(("!platform_table_end", "!platform_data_table_end")):
                break
            if in_table:
                rows.append(ln.split("\t"))
    if not rows:
        raise ValueError(f"No platform table found in {path}")
    header = [h.strip().strip('"') for h in rows[0]]
    id_idx = header.index("ID") if "ID" in header else 0
    gene_idx = next((header.index(c) for c in gene_col_candidates if c in header), None)
    if gene_idx is None:
        raise ValueError(f"No gene-symbol column in {path}; header: {header}")
    probe2gene = {}
    for r in rows[1:]:
        if len(r) > max(id_idx, gene_idx):
            probe2gene[r[id_idx].strip().strip('"')] = r[gene_idx].strip().strip('"')
    return probe2gene


def load_gpl_probe2gene(gpl_id: str = None, path: str = None,
                        destdir: str = "./geo_cache") -> Dict[str, str]:
    """Return a probe -> gene-symbol map for a GEO platform (download or local)."""
    import os
    p = path or _download(gpl_annotation_url(gpl_id),
                          os.path.join(destdir, f"{gpl_id}.annot.gz"))
    return parse_gpl_annotation(p)


def parse_series_matrix(path: str):
    """Parse a GEO *_series_matrix.txt(.gz) file (no GEOparse, no network).

    Returns (X_probes, probe_ids, sample_ids, meta_strings) where X_probes is a
    (samples x probes) float array and meta_strings joins each sample's title,
    source, and characteristics for label matching.
    """
    import gzip
    import io

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        lines = fh.readlines()

    sample_ids: List[str] = []
    meta_cols: Dict[str, List[str]] = {}     # metadata key -> per-sample list
    table_lines: List[str] = []
    in_table = False
    for ln in lines:
        ln = ln.rstrip("\n")
        if ln.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if ln.startswith("!series_matrix_table_end"):
            in_table = False
            continue
        if in_table:
            table_lines.append(ln)
            continue
        if ln.startswith("!Sample_geo_accession"):
            sample_ids = [c.strip().strip('"') for c in ln.split("\t")[1:]]
        elif ln.startswith(("!Sample_title", "!Sample_source_name_ch1",
                            "!Sample_characteristics_ch1", "!Sample_description")):
            key = ln.split("\t", 1)[0]
            vals = [c.strip().strip('"') for c in ln.split("\t")[1:]]
            meta_cols.setdefault(key, [])
            # multiple characteristics lines: concatenate per sample
            if meta_cols[key]:
                meta_cols[key] = [a + " | " + b for a, b in zip(meta_cols[key], vals)]
            else:
                meta_cols[key] = vals

    # Build the expression table.
    import csv
    reader = csv.reader(io.StringIO("\n".join(table_lines)), delimiter="\t")
    rows = [r for r in reader if r and r[0] != ""]
    header = rows[0]
    table_sample_ids = [c.strip().strip('"') for c in header[1:]]
    probe_ids, mat = [], []
    for r in rows[1:]:
        probe_ids.append(r[0].strip().strip('"'))
        vals = []
        for v in r[1:]:
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(np.nan)
        mat.append(vals)
    X = np.array(mat, dtype=float).T            # samples x probes
    if not sample_ids:
        sample_ids = table_sample_ids

    # Join metadata into one searchable string per sample (table order).
    order = {sid: i for i, sid in enumerate(sample_ids)}
    n = len(table_sample_ids)
    meta_strings = []
    for j, sid in enumerate(table_sample_ids):
        idx = order.get(sid, j)
        parts = []
        for key, vals in meta_cols.items():
            if idx < len(vals):
                parts.append(f"{key}: {vals[idx]}")
        meta_strings.append(" ; ".join(parts))
    return X, probe_ids, table_sample_ids, meta_strings


def inspect_geo_characteristics(gse_id: str = None, matrix_path: str = None,
                                destdir: str = "./geo_cache") -> Dict[str, str]:
    """Return {sample_id: characteristics-string} for a GEO series.

    Provide ``gse_id`` (downloaded over HTTPS) or a local ``matrix_path``.
    """
    path = matrix_path or download_geo_matrix(gse_id, destdir=destdir)
    _, _, sample_ids, meta_strings = parse_series_matrix(path)
    return {sid: m for sid, m in zip(sample_ids, meta_strings)}


def load_geo_series(
    gse_id: str = None,
    label_key: str = "",         # documentation only; matching is by substrings
    case_values: Sequence[str] = (),
    control_values: Sequence[str] = (),
    matrix_path: str = None,
    destdir: str = "./geo_cache",
    log_transform: bool = False,
    probe2gene: Optional[Dict[str, str]] = None,
    gwas_prior_map: Optional[Dict[str, float]] = None,
    collapse: str = "variance",
) -> ExpressionDataset:
    """Return a case/control ``ExpressionDataset`` from a GEO series.

    Provide ``gse_id`` (downloaded over HTTPS) or a local ``matrix_path`` (offline
    route). Features are probe-level by default; pass ``probe2gene`` to collapse
    to gene symbols. Labels come from ``case_values`` / ``control_values``
    substring matches against each sample's characteristics.
    """
    path = matrix_path or download_geo_matrix(gse_id, destdir=destdir)
    X_probes, probe_ids, sample_ids, meta_strings = parse_series_matrix(path)
    return build_expression_dataset(
        X_probes, probe_ids, probe2gene, sample_ids, meta_strings,
        case_values, control_values, gwas_prior_map=gwas_prior_map,
        log_transform=log_transform, collapse=collapse,
    )


# ----------------------------------------------------------------------------
# GTEx skeletal-muscle loader (local GCT files from the GTEx portal)
# ----------------------------------------------------------------------------

def load_gtex_muscle(
    gct_path: str,
    sample_attributes_path: str,
    subject_phenotypes_path: Optional[str] = None,
    old_age_bracket: Sequence[str] = ("60-69", "70-79"),
    young_age_bracket: Sequence[str] = ("20-29", "30-39"),
    tissue: str = "Muscle - Skeletal",
    log_transform: bool = True,
) -> ExpressionDataset:
    """Build an old-vs-young skeletal-muscle dataset from local GTEx GCT files.

    GTEx has no sarcopenia labels, so this uses age as an aging proxy: samples in
    ``old_age_bracket`` are label 1, ``young_age_bracket`` label 0. Download from
    the GTEx portal:
      * gene TPM GCT (skeletal muscle), e.g. the muscle-subset gene_tpm file
      * GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt  (SMTSD tissue)
      * GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt (AGE bracket)

    Requires pandas. Returns an ``ExpressionDataset`` (genes x = samples).
    """
    import pandas as pd  # noqa

    # GCT: 2 header lines, then Name, Description, <sample columns...>
    expr = pd.read_csv(gct_path, sep="\t", skiprows=2)
    gene_names = expr["Description"].astype(str).tolist()
    sample_cols = [c for c in expr.columns if c not in ("Name", "Description")]
    X = expr[sample_cols].to_numpy(dtype=float).T   # samples x genes

    attrs = pd.read_csv(sample_attributes_path, sep="\t")
    muscle_ids = set(attrs.loc[attrs.get("SMTSD", "") == tissue, "SAMPID"].astype(str))
    keep_cols = [i for i, s in enumerate(sample_cols) if s in muscle_ids] if muscle_ids else list(range(len(sample_cols)))
    X = X[keep_cols, :]
    kept_samples = [sample_cols[i] for i in keep_cols]

    # Map sample -> subject (GTEX-XXXX) -> age bracket
    def subject_of(sampid: str) -> str:
        parts = sampid.split("-")
        return "-".join(parts[:2]) if len(parts) >= 2 else sampid

    y = None
    if subject_phenotypes_path:
        ph = pd.read_csv(subject_phenotypes_path, sep="\t")
        age_of = {str(r["SUBJID"]): str(r.get("AGE", "")) for _, r in ph.iterrows()}
        labels, keep = [], []
        for i, s in enumerate(kept_samples):
            age = age_of.get(subject_of(s), "")
            if age in old_age_bracket:
                keep.append(i); labels.append(1)
            elif age in young_age_bracket:
                keep.append(i); labels.append(0)
        X = X[keep, :]
        y = np.array(labels, dtype=int)
    if y is None:
        # No phenotype file: return all muscle samples labeled 0 (co-expression use).
        y = np.zeros(X.shape[0], dtype=int)

    if log_transform:
        X = np.log2(np.clip(X, a_min=0, a_max=None) + 1.0)

    return ExpressionDataset(X=X, y=y, gene_names=list(gene_names))


# ----------------------------------------------------------------------------
# RNA-seq cross-technology validation
#   A generic loader for a gene-level RNA-seq expression matrix (counts/TPM),
#   used to test whether a microarray-discovered panel still transfers to an
#   independent RNA-seq cohort. Works for a GEO supplementary matrix, a GTEx
#   per-tissue GCT, or any user table with a gene-symbol column + sample columns.
# ----------------------------------------------------------------------------

def geo_suppl_url(gse_id: str, filename: str) -> str:
    """HTTPS URL of a named GEO series supplementary file."""
    return (f"https://ftp.ncbi.nlm.nih.gov/geo/series/{_geo_stub(gse_id)}/{gse_id}/"
            f"suppl/{filename}")


def download_geo_suppl(gse_id: str, filename: str, destdir: str = "./geo_cache",
                       timeout: int = 120) -> str:
    """Download a named GEO supplementary file (e.g. an RNA-seq counts matrix)."""
    import os
    return _download(geo_suppl_url(gse_id, filename),
                     os.path.join(destdir, filename), timeout)


def geo_age_labels(matrix_path: str, old_min: float = 60.0, young_max: float = 40.0,
                   age_key: str = "age"):
    """Derive {sample_id: 0/1} old/young labels from a GEO series matrix by age.

    Parses a numeric age from each sample's characteristics (a field whose name
    contains ``age_key``); samples with age >= ``old_min`` are label 1 (aged),
    age <= ``young_max`` are label 0 (young), others are dropped. Returns a dict.
    """
    import re
    _, _, sample_ids, meta_strings = parse_series_matrix(matrix_path)
    # Capture the number that follows the age field, e.g. "age: 72", "Age (yr) 72",
    # not an incidental digit like the "1" in "characteristics_ch1".
    pat = re.compile(rf"\b{re.escape(age_key)}\b[^0-9]*?(\d+(?:\.\d+)?)", re.IGNORECASE)
    labels = {}
    for sid, blob in zip(sample_ids, meta_strings):
        mm = pat.search(str(blob))
        if not mm:
            continue
        m = float(mm.group(1))
        if m >= old_min:
            labels[sid] = 1
        elif m <= young_max:
            labels[sid] = 0
    return labels


def _read_expression_table(path: str, sep: str = "\t", gct: str = "auto"):
    """Read a (genes x samples) expression table into (gene_names, sample_ids, X_gs).

    Handles plain TSV/CSV and GCT (2 header lines + Name/Description). ``X_gs`` is
    genes-as-rows. Gzip is auto-detected by extension.
    """
    import gzip
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        first = fh.readline()
        is_gct = gct is True or (gct == "auto" and first.startswith("#1.2"))
        if is_gct:
            fh.readline()                      # dims line
            header = fh.readline().rstrip("\n").split("\t")
            gcol = 1 if header[:2] == ["Name", "Description"] or "Description" in header[:2] else 0
            sample_ids = header[2:]
            gene_names, rows = [], []
            for ln in fh:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                gene_names.append(parts[gcol].strip())
                rows.append(parts[2:])
        else:
            header = first.rstrip("\n").split(sep)
            sample_ids = header[1:]
            gene_names, rows = [], []
            for ln in fh:
                parts = ln.rstrip("\n").split(sep)
                if len(parts) < 2:
                    continue
                gene_names.append(parts[0].strip().strip('"'))
                rows.append(parts[1:])
    X_gs = np.array([[float(v) if v not in ("", "NA", "NaN") else np.nan for v in r]
                     for r in rows], dtype=float)
    sample_ids = [s.strip().strip('"') for s in sample_ids]
    return gene_names, sample_ids, X_gs


def load_rnaseq_matrix(
    path: str,
    case_ids: Optional[Sequence[str]] = None,
    control_ids: Optional[Sequence[str]] = None,
    labels: Optional[Dict[str, int]] = None,
    sep: str = "\t",
    gct: str = "auto",
    log_transform: bool = True,
    id_map: Optional[Dict[str, str]] = None,
    collapse: str = "variance",
) -> ExpressionDataset:
    """Load a gene-level RNA-seq matrix into an ``ExpressionDataset``.

    The table is genes-as-rows, samples-as-columns (TSV/CSV or GCT). Labels are
    given either by explicit ``case_ids`` / ``control_ids`` (label 1 / 0) or a
    ``labels`` dict {sample_id: 0/1}. Gene identifiers are collapsed to symbols
    (highest-variance row per symbol); pass ``id_map`` to translate Ensembl (or
    other) IDs to symbols first (version suffixes like ``.1`` are stripped).
    """
    gene_ids, sample_ids, X_gs = _read_expression_table(path, sep=sep, gct=gct)

    if id_map is not None:
        gene_ids = [id_map.get(g, id_map.get(g.split(".")[0], g)) for g in gene_ids]

    # Build sample labels.
    lab = dict(labels) if labels else {}
    if case_ids or control_ids:
        for s in (case_ids or []):
            lab[s] = 1
        for s in (control_ids or []):
            lab[s] = 0
    if not lab:
        raise ValueError("Provide case_ids/control_ids or a labels dict.")

    keep_cols, y = [], []
    for j, sid in enumerate(sample_ids):
        if sid in lab:
            keep_cols.append(j); y.append(int(lab[sid]))
    if not keep_cols:
        raise ValueError("No matrix columns matched the provided sample labels "
                         f"(matrix has {len(sample_ids)} samples).")
    X = X_gs[:, keep_cols].T                     # samples x genes
    y = np.array(y, dtype=int)

    if log_transform:
        X = np.log2(np.clip(X, a_min=0, a_max=None) + 1.0)

    # Collapse duplicate gene symbols (variance) to one column each.
    probe2gene = {g: g for g in gene_ids}
    X_genes, gene_names = collapse_probes_to_genes(X, list(gene_ids), probe2gene, method=collapse)
    return ExpressionDataset(X=X_genes, y=y, gene_names=list(gene_names))


# ----------------------------------------------------------------------------
# UK Biobank GWAS prior
# ----------------------------------------------------------------------------

def load_gwas_prior(
    path: str,
    gene_names: Sequence[str],
    gene_col: str = "gene",
    score_col: str = "score",
    sep: str = "\t",
) -> np.ndarray:
    """Load a per-gene GWAS prior aligned to ``gene_names``.

    ``path`` is a table with a gene-symbol column and a numeric score column
    (e.g. -log10 p from a MAGMA/gene-based test on UK Biobank grip-strength /
    lean-mass GWAS). Genes absent from the table get prior 0; the result is
    normalized to [0, 1]. Returns a length-len(gene_names) array.
    """
    import pandas as pd  # noqa

    tbl = pd.read_csv(path, sep=sep)
    score_map = {str(g): float(s) for g, s in zip(tbl[gene_col], tbl[score_col])}
    prior = np.array([score_map.get(str(g), 0.0) for g in gene_names], dtype=float)
    if prior.max() > 0:
        prior = prior / prior.max()
    return prior
