"""Annotation-only checks for Table S1 and the supplementary analyses. No expression value is read.
  1. how the deposited values of GSE1428 were produced, as far as the record says
  2. the GEO record of GSE164471 (its series matrix is not in geo_cache)
  3. pairs of validation series that list the same source publication: do the records point to shared participants?
"""
import glob, gzip, io, urllib.request
from collections import Counter


def record(src):
    """Series fields and per-sample fields of a series matrix (path or open text handle), up to the value table."""
    fh = gzip.open(src, "rt", errors="replace") if isinstance(src, str) else src
    ser, sam = {}, {}
    for ln in fh:
        if ln.startswith("!series_matrix_table_begin"):
            break
        k, _, v = ln.rstrip("\n").partition("\t")
        vals = [x.strip('"') for x in v.split("\t")]
        if k.startswith("!Series_"):
            ser.setdefault(k, []).extend(vals)
        elif k.startswith("!Sample_"):
            sam.setdefault(k, []).append(vals)
    return ser, sam


def local(gse):
    f = sorted(glob.glob(f"geo_cache/{gse}[-_]*series_matrix.txt.gz"))
    return record(f[0]) if f else (None, None)


def show_series(ser, keys, width=700):
    for k in keys:
        if k in ser:
            print(f"  {k[8:]}: {' || '.join(ser[k])[:width]}")


def show_samples(sam, keys, width=260):
    for k in keys:
        for row in sam.get(k, []):
            c = Counter(row)
            print(f"  {k[8:]} ({len(c)} distinct of {len(row)}): {' || '.join(x[:120] for x, _ in c.most_common(3))[:width]}")


print("### 1. GSE1428: processing of the deposited values")
ser, sam = local("GSE1428")
show_series(ser, ["!Series_summary", "!Series_overall_design", "!Series_supplementary_file"])
show_samples(sam, ["!Sample_title", "!Sample_description", "!Sample_data_processing", "!Sample_scan_protocol", "!Sample_hyb_protocol",
                   "!Sample_label_protocol", "!Sample_supplementary_file", "!Sample_submission_date"])

print("\n### 2. GSE164471: GEO record")
try:
    u = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164471/matrix/GSE164471_series_matrix.txt.gz"
    ser, sam = record(io.TextIOWrapper(gzip.GzipFile(fileobj=urllib.request.urlopen(u, timeout=120)), errors="replace"))
    show_series(ser, ["!Series_title", "!Series_pubmed_id", "!Series_platform_id", "!Series_submission_date", "!Series_contact_institute"], 200)
    print("  samples:", len(ser.get("!Series_sample_id", [""])[0].split()))
except Exception as exc:
    print(f"  not read: {type(exc).__name__}: {exc}")

print("\n### 3. Validation series that list the same source publication")
for g1, g2 in (("GSE56814", "GSE56815"), ("GSE34248", "GSE41662")):
    recs = {}
    for g in (g1, g2):
        ser, sam = local(g)
        if ser is None:
            print(f"  {g}: not in geo_cache"); continue
        recs[g] = sam
        print(f"\n  {g}")
        show_series(ser, ["!Series_title", "!Series_relation", "!Series_overall_design", "!Series_summary"], 900)
        show_samples(sam, ["!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1", "!Sample_description", "!Sample_relation"])
    if len(recs) == 2:
        keys = {}
        for g, sam in recs.items():
            rows = sam.get("!Sample_characteristics_ch1", [])
            keys[g] = [tuple(r[i] for r in rows) for i in range(len(rows[0]))] if rows else []
        a, b = Counter(keys[g1]), Counter(keys[g2])
        print(f"\n  {g1} against {g2}: characteristics per sample: {len(a)} distinct combinations in {sum(a.values())} samples, and {len(b)} in {sum(b.values())};"
              f" combinations present in both: {len(set(a) & set(b))}")
        t1 = set(recs[g1].get("!Sample_title", [[]])[0]); t2 = set(recs[g2].get("!Sample_title", [[]])[0])
        print(f"  identical sample titles in both: {len(t1 & t2)} of {len(t1)} and {len(t2)}")
