"""
Strengthened external validation for the manuscript:
  * external AUC with 95% bootstrap CI and a permutation p-value, on one or two
    independent validation cohorts (triangulation),
  * a per-solver comparison (RQAOA vs SA / greedy-mRMR / LASSO) showing whether
    the quantum-selected panel generalizes on par with classical ones,
  * selection stability: bootstrap the discovery cohort and report how often each
    gene (e.g. HOXB2) is re-selected.

Inspect each series first (run_real_geo.py --gse ... --inspect) to set labels.

Example (discovery GSE1428, validation GSE9103, third cohort GSE28422):
  python examples/run_strengthened_validation.py \
     --gse-a GSE1428 --case-a Older --control-a Young \
     --gse-b GSE9103 --case-b "Old sedentary" --control-b "Young sedentary" \
     --gse-c GSE28422 --case-c old --control-c young \
     --k 8 --prescreen 24 --backend cudaq --stability-boot 20
"""

import argparse

from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
)
from sarcopenia_qaoa.validation import (
    select_panel, bootstrap_external_auc, permutation_test_external_auc,
    selection_stability, solver_external_comparison,
)


def load_geo_genes(gse, case, control, destdir, log_transform=False):
    matrix = download_geo_matrix(gse, destdir=destdir)
    gpl = series_platform_id(matrix)
    p2g = load_gpl_probe2gene(gpl, destdir=destdir)
    ds = load_geo_series(gse_id=gse, matrix_path=matrix, case_values=case,
                         control_values=control, probe2gene=p2g, log_transform=log_transform)
    print(f"  {gse} ({gpl}): {ds.n_samples} samples x {ds.n_genes} genes "
          f"({int(ds.y.sum())} case / {int((ds.y == 0).sum())} control)")
    return ds


def main():
    ap = argparse.ArgumentParser(description="Strengthened cross-cohort validation")
    ap.add_argument("--gse-a", required=True); ap.add_argument("--case-a", nargs="+", required=True)
    ap.add_argument("--control-a", nargs="+", required=True)
    ap.add_argument("--gse-b", required=True); ap.add_argument("--case-b", nargs="+", required=True)
    ap.add_argument("--control-b", nargs="+", required=True)
    ap.add_argument("--gse-c", default=None); ap.add_argument("--case-c", nargs="+", default=None)
    ap.add_argument("--control-c", nargs="+", default=None)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for AUC CI")
    ap.add_argument("--n-perm", type=int, default=2000, help="permutations for p-value")
    ap.add_argument("--stability-boot", type=int, default=20, help="discovery-cohort resamples (re-runs RQAOA)")
    ap.add_argument("--destdir", default="./geo_cache"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading cohorts (gene-level) ...")
    A = load_geo_genes(args.gse_a, args.case_a, args.control_a, args.destdir)
    B = load_geo_genes(args.gse_b, args.case_b, args.control_b, args.destdir)
    C = None
    if args.gse_c:
        C = load_geo_genes(args.gse_c, args.case_c, args.control_c, args.destdir)

    print("\n[1] Discovery panel (RQAOA) ...")
    panel = select_panel(A, k=args.k, prescreen=args.prescreen, method="rqaoa",
                         backend=args.backend, seed=args.seed)
    print("    Panel:", ", ".join(panel))

    print("\n[2] External AUC with 95% CI and permutation p-value")
    for name, V in [(args.gse_b, B)] + ([(args.gse_c, C)] if C is not None else []):
        auc, lo, hi, ng = bootstrap_external_auc(A, V, panel, n_boot=args.n_boot, seed=args.seed)
        _, p = permutation_test_external_auc(A, V, panel, n_perm=args.n_perm, seed=args.seed)
        print(f"    {name}: AUC {auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  p={p:.4f}  ({ng} panel genes present)")

    print("\n[3] Per-solver external comparison on", args.gse_b, "(does quantum generalize on par?)")
    rows = solver_external_comparison(A, B, k=args.k, prescreen=args.prescreen,
                                      backend=args.backend, seed=args.seed, n_boot=args.n_boot)
    print(f"    {'solver':<10}{'#genes':>7}{'AUC':>8}{'95% CI':>18}")
    for r in rows:
        print(f"    {r['solver']:<10}{r['n_genes']:>7}{r['auc']:>8.3f}   [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")

    print(f"\n[4] Selection stability on {args.gse_a} ({args.stability_boot} bootstraps, RQAOA)")
    freq = selection_stability(A, k=args.k, prescreen=args.prescreen, method="rqaoa",
                               backend=args.backend, n_boot=args.stability_boot, seed=args.seed)
    for g, f in freq[:12]:
        star = "  <- HOXB2" if g == "HOXB2" else ""
        print(f"    {g:<12}{f*100:5.0f}% of resamples{star}")

    print("\nDone. These numbers upgrade Fig 3 / Table 2 and the Discussion (CIs, p, stability, solver parity).")


if __name__ == "__main__":
    main()
