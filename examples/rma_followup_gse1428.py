"""Follow-up to rma_sensitivity_gse1428.py (exploratory): rank of the frozen pool genes under RMA, and raw
perfect-match intensity by scan date and age group.   python examples/rma_followup_gse1428.py"""
import os, numpy as np, pandas as pd
os.environ["SQ_NORMALIZE"] = "quantile"
from sarcopenia_qaoa import audit
FROZEN = "AIMP2 ATG5 ATP5C1 C1QA CEBPB CHCHD3 COX5A DAAM2 FAM69A FEZ2 H3F3AP4 HMGXB4 HOXB2 MDH2 MRPS33 MYL6B PCDHGA1 PCNT SLC38A1 SLIT2 SUCLG1 TBC1D1 TMX2 TPI1".split()
def welch(X, y):
    a, b = X[y == 1], X[y == 0]
    return (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)
tab = {}
for name, spec in (("deposited", "GSE1428|Older|Young"), ("RMA", "GSE1428|Older|Young|prereg_out/rma/GSE1428_RMA_series_matrix.txt.gz")):
    c = audit.load_from_spec(spec); g = list(c.ds.gene_names); t = welch(c.ds.X, c.ds.y)
    rank = {g[j]: r + 1 for r, j in enumerate(np.argsort(-np.abs(t)))}
    tab[name + " rank"] = {x: rank.get(x) for x in FROZEN}; tab[name + " t"] = {x: round(float(t[g.index(x)]), 2) if x in rank else None for x in FROZEN}
    if name == "RMA":
        y, ids = c.ds.y, c.sample_ids
print("\n### rank by |Welch t| among all genes and t (older minus young) of the 24 frozen pool genes")
print(pd.DataFrame(tab).sort_values("RMA rank").to_string())
q = pd.read_csv("prereg_out/rma/GSE1428_cel_qc.tsv", sep="\t").set_index("sample").loc[ids]
q["group"] = np.where(y == 1, "older", "young"); q["date"] = q["scan_date"].astype(str).str.slice(0, 8)
print("\n### raw perfect-match intensity (median log2) by scan date and group: mean (arrays)")
print(q.groupby(["date", "group"])["log2_pm_median"].agg(["mean", "count"]).round(3).to_string())
print(q.groupby("date")["log2_pm_median"].agg(["mean", "count"]).round(3).to_string())
