"""
Sex-stratified external validation (addresses the male-only discovery critique).

The discovery cohort (GSE1428) is male-only. GSE28422 contains BOTH sexes at
pre-training baseline, so we can ask whether a panel discovered in male muscle
still separates aged from young muscle in FEMALES, and in males, separately.

For each stratum we train the discovery-panel classifier on GSE1428 and report
external AUC with a 95% bootstrap CI and a permutation p-value on:
    * GSE28422 males    (Pre_Male_Old   vs Pre_Male_Young)
    * GSE28422 females  (Pre_Female_Old vs Pre_Female_Young)
    * GSE28422 combined (both sexes)

Example:
  python examples/run_sex_stratified.py \
     --gse-a GSE1428 --case-a Older --control-a Young \
     --gse-c GSE28422 \
     --panel CLEC1B CYP27A1 FXYD2 FZD1 HOXB2 NDN TMEM11 \
     --backend cudaq
(omit --panel to re-select the panel on GSE1428 with RQAOA instead.)
"""

import argparse

from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
)
from sarcopenia_qaoa.validation import (
    select_panel, bootstrap_external_auc, permutation_test_external_auc,
)


def load_geo_genes(gse, case, control, destdir, log_transform=False, p2g=None, matrix=None):
    matrix = matrix or download_geo_matrix(gse, destdir=destdir)
    if p2g is None:
        gpl = series_platform_id(matrix)
        p2g = load_gpl_probe2gene(gpl, destdir=destdir)
    ds = load_geo_series(gse_id=gse, matrix_path=matrix, case_values=case,
                         control_values=control, probe2gene=p2g, log_transform=log_transform)
    return ds, p2g, matrix


def main():
    ap = argparse.ArgumentParser(description="Sex-stratified external validation on GSE28422")
    ap.add_argument("--gse-a", required=True); ap.add_argument("--case-a", nargs="+", required=True)
    ap.add_argument("--control-a", nargs="+", required=True)
    ap.add_argument("--gse-c", default="GSE28422")
    ap.add_argument("--male-old", nargs="+", default=["Pre_Male_Old"])
    ap.add_argument("--male-young", nargs="+", default=["Pre_Male_Young"])
    ap.add_argument("--female-old", nargs="+", default=["Pre_Female_Old"])
    ap.add_argument("--female-young", nargs="+", default=["Pre_Female_Young"])
    ap.add_argument("--panel", nargs="+", default=None, help="explicit panel genes (else re-select on A)")
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--destdir", default="./geo_cache"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading discovery cohort ...")
    A, _, _ = load_geo_genes(args.gse_a, args.case_a, args.control_a, args.destdir)
    print(f"  {args.gse_a}: {A.n_samples} samples x {A.n_genes} genes")

    if args.panel:
        panel = list(args.panel)
        print(f"\nUsing supplied panel ({len(panel)}): {', '.join(panel)}")
    else:
        panel = select_panel(A, k=args.k, prescreen=args.prescreen, method="rqaoa",
                             backend=args.backend, seed=args.seed)
        print(f"\nRQAOA panel ({len(panel)}): {', '.join(panel)}")

    # Load the three GSE28422 strata (reuse platform annotation + matrix download once).
    print("\nLoading GSE28422 strata ...")
    male, p2g, matrix = load_geo_genes(args.gse_c, args.male_old, args.male_young, args.destdir)
    female, _, _ = load_geo_genes(args.gse_c, args.female_old, args.female_young, args.destdir,
                                  p2g=p2g, matrix=matrix)
    combined, _, _ = load_geo_genes(
        args.gse_c, args.male_old + args.female_old, args.male_young + args.female_young,
        args.destdir, p2g=p2g, matrix=matrix)

    strata = [("Males",    male),
              ("Females",  female),
              ("Combined", combined)]

    print(f"\n{'Stratum':<10}{'n(old/young)':>16}{'AUC':>8}{'95% CI':>18}{'p':>10}")
    for name, V in strata:
        n_old = int(V.y.sum()); n_yng = int((V.y == 0).sum())
        auc, lo, hi, ng = bootstrap_external_auc(A, V, panel, n_boot=args.n_boot, seed=args.seed)
        _, pval = permutation_test_external_auc(A, V, panel, n_perm=args.n_perm, seed=args.seed)
        print(f"{name:<10}{f'{n_old}/{n_yng}':>16}{auc:>8.3f}"
              f"{f'[{lo:.3f}, {hi:.3f}]':>18}{pval:>10.4f}   ({ng} genes)")

    print("\nDone. A male-discovered panel that still separates aged from young "
          "muscle in FEMALES is direct evidence the signature is not sex-specific.")


if __name__ == "__main__":
    main()
