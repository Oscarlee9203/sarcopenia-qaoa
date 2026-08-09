"""Evaluate a FIXED gene panel's external AUC (bootstrap CI + permutation p) on a
validation cohort. No RQAOA/GPU — just logistic regression. Used for the honest,
reproducible consensus-panel numbers.

Example (consensus panel on GSE28422):
  python examples/run_fixed_panel.py \
     --gse-a GSE1428 --case-a Older --control-a Young \
     --gse-b GSE28422 --case-b Pre_Male_Old Pre_Female_Old \
                       --control-b Pre_Male_Young Pre_Female_Young \
     --panel HOXB2 FZD1 FZD2 WNT11 GADD45G NDN
"""
import argparse
from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
)
from sarcopenia_qaoa.validation import (
    align_by_gene, bootstrap_external_auc, permutation_test_external_auc,
)


def load(gse, case, control, destdir):
    m = download_geo_matrix(gse, destdir=destdir)
    p2g = load_gpl_probe2gene(series_platform_id(m), destdir=destdir)
    ds = load_geo_series(gse_id=gse, matrix_path=m, case_values=case,
                         control_values=control, probe2gene=p2g)
    print(f"  {gse}: {ds.n_samples} samples x {ds.n_genes} genes "
          f"({int(ds.y.sum())}/{int((ds.y==0).sum())})")
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gse-a", required=True); ap.add_argument("--case-a", nargs="+", required=True)
    ap.add_argument("--control-a", nargs="+", required=True)
    ap.add_argument("--gse-b", required=True); ap.add_argument("--case-b", nargs="+", required=True)
    ap.add_argument("--control-b", nargs="+", required=True)
    ap.add_argument("--panel", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--destdir", default="./geo_cache"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print("Loading ...")
    A = load(args.gse_a, args.case_a, args.control_a, args.destdir)
    B = load(args.gse_b, args.case_b, args.control_b, args.destdir)
    A, B = align_by_gene(A, B)
    auc, lo, hi, ng = bootstrap_external_auc(A, B, args.panel, n_boot=args.n_boot, seed=args.seed)
    _, p = permutation_test_external_auc(A, B, args.panel, n_perm=args.n_perm, seed=args.seed)
    present = [g for g in args.panel if g in set(B.gene_names)]
    print(f"\nPanel ({ng}/{len(args.panel)} present): {', '.join(present)}")
    print(f"External AUC on {args.gse_b}: {auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  p={p:.4f}")


if __name__ == "__main__":
    main()
