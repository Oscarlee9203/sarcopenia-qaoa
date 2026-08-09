"""
Run the full pipeline on a REAL GEO case/control muscle dataset.

Requires internet + the bio extras:  pip install -e ".[ml,bio]"

Two-step workflow, because GEO metadata formatting varies by series:

  1. Inspect how samples are labeled, then pick case/control substrings:
       python examples/run_real_geo.py --gse GSE1428 --inspect

  2. Run the pipeline (defaults are tuned for GSE1428: aged vs young muscle):
       python examples/run_real_geo.py --gse GSE1428 \
           --case senior old --control young \
           --backend cudaq --rqaoa --prescreen 24 --k 8

Optionally fuse a UK Biobank GWAS prior (a TSV of gene<TAB>score):
       ... --gwas ukb_grip_gene_scores.tsv
"""

import argparse

from sarcopenia_qaoa import run_pipeline, PipelineConfig
from sarcopenia_qaoa.data_real import (
    inspect_geo_characteristics, load_geo_series, load_gwas_prior,
    download_geo_matrix, series_platform_id, load_gpl_probe2gene,
)


def main():
    ap = argparse.ArgumentParser(description="Run pipeline on a real GEO series")
    ap.add_argument("--gse", default="GSE1428", help="GEO series accession")
    ap.add_argument("--matrix-path", default=None,
                    help="local *_series_matrix.txt.gz (offline route; skips download)")
    ap.add_argument("--inspect", action="store_true", help="print sample characteristics and exit")
    ap.add_argument("--case", nargs="+", default=["senior", "old", "aged"],
                    help="substrings that mark a case (label 1)")
    ap.add_argument("--control", nargs="+", default=["young"],
                    help="substrings that mark a control (label 0)")
    ap.add_argument("--log-transform", action="store_true", help="apply log2(x+1) (raw counts)")
    ap.add_argument("--genes", action="store_true",
                    help="collapse probes to gene symbols via the platform annotation")
    ap.add_argument("--gwas", default=None, help="TSV of gene<TAB>score for the GWAS prior")
    ap.add_argument("--destdir", default="./geo_cache")
    # pipeline knobs
    ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--backend", default="numpy", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--target", default="nvidia")
    ap.add_argument("--rqaoa", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.inspect:
        chars = inspect_geo_characteristics(args.gse, matrix_path=args.matrix_path,
                                            destdir=args.destdir)
        print(f"{args.gse}: {len(chars)} samples\n")
        for sid, blob in list(chars.items())[:12]:
            print(f"  {sid}: {blob[:140]}")
        print("\nPick --case / --control substrings from the characteristics above.")
        return

    def loader():
        probe2gene = None
        matrix_path = args.matrix_path
        if args.genes:
            # Resolve the matrix, detect its platform, fetch the annotation.
            matrix_path = matrix_path or download_geo_matrix(args.gse, destdir=args.destdir)
            gpl = series_platform_id(matrix_path)
            print(f"Mapping probes -> genes via platform {gpl} ...")
            probe2gene = load_gpl_probe2gene(gpl, destdir=args.destdir)
        ds = load_geo_series(
            gse_id=args.gse, label_key="(see characteristics)",
            case_values=args.case, control_values=args.control,
            matrix_path=matrix_path, destdir=args.destdir,
            log_transform=args.log_transform, probe2gene=probe2gene,
        )
        if args.gwas:
            ds.gwas_prior = load_gwas_prior(args.gwas, ds.gene_names)
        print(f"Loaded {args.gse}: {ds.n_samples} samples x {ds.n_genes} genes "
              f"({int(ds.y.sum())} cases / {int((ds.y == 0).sum())} controls)")
        return ds

    cfg = PipelineConfig(
        dataset_loader=loader, n_prescreen=args.prescreen, k=args.k,
        qaoa_backend=args.backend, cudaq_target=args.target,
        use_rqaoa=args.rqaoa, gamma=0.5 if args.gwas else 0.0, seed=args.seed,
    )
    result = run_pipeline(cfg)
    print("\n=== Solver comparison (real data) ===")
    print(result.report())
    best = result.scores[0]
    print(f"\nTop panel ({best.solver}): {', '.join(best.genes)}")
    print("Next: assess literature novelty of these genes and validate on a held-out GEO series.")


if __name__ == "__main__":
    main()
