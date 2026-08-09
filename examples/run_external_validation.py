"""
External validation: select a gene panel on dataset A and test whether it
generalizes to an INDEPENDENT dataset B (proposal section 5.6).

Both datasets are loaded gene-level (probes collapsed via their platform), then
aligned on shared gene symbols. Inspect each series first to set case/control:

    python examples/run_real_geo.py --gse GSE1428 --inspect
    python examples/run_real_geo.py --gse GSE9103 --inspect     # a candidate B

Then validate (labels can differ per dataset):

    python examples/run_external_validation.py \
        --gse-a GSE1428 --case-a Older --control-a Young \
        --gse-b GSE9103 --case-b old   --control-b young \
        --k 8 --prescreen 24 --method rqaoa --backend cudaq
"""

import argparse

from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
)
from sarcopenia_qaoa.validation import cross_dataset_validation


def load_geo_genes(gse, case, control, destdir, log_transform):
    matrix = download_geo_matrix(gse, destdir=destdir)
    gpl = series_platform_id(matrix)
    print(f"  {gse}: platform {gpl}")
    p2g = load_gpl_probe2gene(gpl, destdir=destdir)
    ds = load_geo_series(gse_id=gse, matrix_path=matrix, case_values=case,
                         control_values=control, probe2gene=p2g,
                         log_transform=log_transform)
    print(f"  {gse}: {ds.n_samples} samples x {ds.n_genes} genes "
          f"({int(ds.y.sum())} case / {int((ds.y == 0).sum())} control)")
    return ds


def main():
    ap = argparse.ArgumentParser(description="Cross-dataset external validation")
    ap.add_argument("--gse-a", required=True, help="selection dataset")
    ap.add_argument("--case-a", nargs="+", required=True)
    ap.add_argument("--control-a", nargs="+", required=True)
    ap.add_argument("--gse-b", required=True, help="independent validation dataset")
    ap.add_argument("--case-b", nargs="+", required=True)
    ap.add_argument("--control-b", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--method", default="sa", choices=["sa", "rqaoa"])
    ap.add_argument("--backend", default="numpy", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--log-transform", action="store_true")
    ap.add_argument("--destdir", default="./geo_cache")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("Loading dataset A (selection) ...")
    ds_a = load_geo_genes(args.gse_a, args.case_a, args.control_a, args.destdir, args.log_transform)
    print("Loading dataset B (validation) ...")
    ds_b = load_geo_genes(args.gse_b, args.case_b, args.control_b, args.destdir, args.log_transform)

    print("\nRunning cross-dataset validation ...")
    res = cross_dataset_validation(
        ds_a, ds_b, k=args.k, prescreen=args.prescreen,
        method=args.method, backend=args.backend, seed=args.seed,
    )
    print("\n=== External validation (A = {}, B = {}) ===".format(args.gse_a, args.gse_b))
    print(res.report())
    print("\nInterpretation: AUC on B near 0.5 = the panel does not generalize; "
          "clearly above 0.5 = the signal reproduces in an independent cohort. "
          "Overlap genes are the most stable candidates.")


if __name__ == "__main__":
    main()
