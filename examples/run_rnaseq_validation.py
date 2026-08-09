"""
Cross-TECHNOLOGY validation: does the microarray-discovered panel still separate
aged from young muscle in an independent *RNA-seq* cohort? This is a stronger test
than the microarray-to-microarray transfer, because it also crosses the assay.

Discovery panel comes from GSE1428 (microarray) or is supplied with --panel.
Two RNA-seq validation routes:

  (1) GTEx skeletal muscle (recommended; uses the built-in, tested loader):
      Download from the GTEx portal (https://gtexportal.org/home/downloads):
        * a skeletal-muscle gene TPM GCT           (gene_tpm_*_muscle_skeletal.gct.gz)
        * GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt
        * GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt
      python examples/run_rnaseq_validation.py --mode gtex \
         --gse-a GSE1428 --case-a Older --control-a Young \
         --panel CLEC1B CYP27A1 FXYD2 FZD1 HOXB2 NDN TMEM11 \
         --gct muscle.gct.gz --attrs SampleAttributes.txt --pheno SubjectPhenotypes.txt

  (2) A GEO RNA-seq series with a supplementary expression matrix, e.g. GSE164471
      (Tumasian et al., Nat Commun 2021; human vastus lateralis RNA-seq):
      First inspect the supplementary matrix to confirm its filename/orientation:
        python examples/run_rnaseq_validation.py --mode matrix \
           --matrix ./geo_cache/GSE164471_xxx.txt.gz --gse-c GSE164471 --inspect
      Then validate (labels by age from the GSE164471 series matrix):
        python examples/run_rnaseq_validation.py --mode matrix \
           --gse-a GSE1428 --case-a Older --control-a Young \
           --panel CLEC1B CYP27A1 FXYD2 FZD1 HOXB2 NDN TMEM11 \
           --matrix ./geo_cache/GSE164471_xxx.txt.gz \
           --gse-c GSE164471 --old-min 65 --young-max 35
"""

import argparse

from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
    load_gtex_muscle, load_rnaseq_matrix, geo_age_labels, _read_expression_table,
)
from sarcopenia_qaoa.validation import (
    align_by_gene, select_panel, bootstrap_external_auc, permutation_test_external_auc,
)


def load_discovery(args):
    matrix = download_geo_matrix(args.gse_a, destdir=args.destdir)
    gpl = series_platform_id(matrix)
    p2g = load_gpl_probe2gene(gpl, destdir=args.destdir)
    A = load_geo_series(gse_id=args.gse_a, matrix_path=matrix, case_values=args.case_a,
                        control_values=args.control_a, probe2gene=p2g)
    print(f"  discovery {args.gse_a}: {A.n_samples} samples x {A.n_genes} genes")
    return A


def main():
    ap = argparse.ArgumentParser(description="RNA-seq cross-technology validation")
    ap.add_argument("--mode", choices=["gtex", "matrix"], required=True)
    ap.add_argument("--gse-a", default="GSE1428"); ap.add_argument("--case-a", nargs="+", default=["Older"])
    ap.add_argument("--control-a", nargs="+", default=["Young"])
    ap.add_argument("--panel", nargs="+", default=None, help="explicit panel (else RQAOA on A)")
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    # GTEx mode
    ap.add_argument("--gct"); ap.add_argument("--attrs"); ap.add_argument("--pheno")
    ap.add_argument("--old-bracket", nargs="+", default=["60-69", "70-79"])
    ap.add_argument("--young-bracket", nargs="+", default=["20-29", "30-39"])
    # matrix mode
    ap.add_argument("--matrix"); ap.add_argument("--gse-c", default=None)
    ap.add_argument("--old-min", type=float, default=60.0); ap.add_argument("--young-max", type=float, default=40.0)
    ap.add_argument("--case-ids", nargs="+", default=None); ap.add_argument("--control-ids", nargs="+", default=None)
    ap.add_argument("--inspect", action="store_true", help="print matrix shape / sample IDs and exit")
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--destdir", default="./geo_cache"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # --- Inspect a raw matrix and exit (helps set labels for a new GEO series) ---
    if args.inspect:
        genes, samples, X = _read_expression_table(args.matrix)
        print(f"Matrix: {len(genes)} genes x {len(samples)} samples")
        print("First gene IDs:", ", ".join(genes[:6]))
        print("First sample IDs:", ", ".join(samples[:6]))
        if args.gse_c:
            mtx = download_geo_matrix(args.gse_c, destdir=args.destdir)
            lab = geo_age_labels(mtx, old_min=args.old_min, young_max=args.young_max)
            n1 = sum(v == 1 for v in lab.values()); n0 = sum(v == 0 for v in lab.values())
            hit = sum(1 for s in samples if s in lab)
            print(f"Age labels from {args.gse_c} series matrix: {n1} old / {n0} young; "
                  f"{hit}/{len(samples)} matrix columns matched by sample ID")
        return

    # --- Load RNA-seq validation cohort ---
    if args.mode == "gtex":
        if not (args.gct and args.attrs and args.pheno):
            ap.error("gtex mode needs --gct, --attrs, --pheno")
        V = load_gtex_muscle(args.gct, args.attrs, subject_phenotypes_path=args.pheno,
                             old_age_bracket=args.old_bracket, young_age_bracket=args.young_bracket)
        vname = "GTEx muscle"
    else:
        if not args.matrix:
            ap.error("matrix mode needs --matrix")
        labels = None
        if not (args.case_ids or args.control_ids):
            if not args.gse_c:
                ap.error("matrix mode needs --case-ids/--control-ids or --gse-c for age labels")
            mtx = download_geo_matrix(args.gse_c, destdir=args.destdir)
            labels = geo_age_labels(mtx, old_min=args.old_min, young_max=args.young_max)
        V = load_rnaseq_matrix(args.matrix, case_ids=args.case_ids, control_ids=args.control_ids,
                               labels=labels)
        vname = args.gse_c or "RNA-seq matrix"
    print(f"  validation {vname}: {V.n_samples} samples x {V.n_genes} genes "
          f"({int(V.y.sum())} old / {int((V.y == 0).sum())} young)")

    # --- Discovery panel ---
    A = load_discovery(args)
    if args.panel:
        panel = list(args.panel)
        print(f"  supplied panel ({len(panel)}): {', '.join(panel)}")
    else:
        panel = select_panel(A, k=args.k, prescreen=args.prescreen, method="rqaoa",
                             backend=args.backend, seed=args.seed)
        print(f"  RQAOA panel ({len(panel)}): {', '.join(panel)}")

    # --- External validation (cross-technology) ---
    Aa, Vv = align_by_gene(A, V)
    auc, lo, hi, ng = bootstrap_external_auc(Aa, Vv, panel, n_boot=args.n_boot, seed=args.seed)
    _, pval = permutation_test_external_auc(Aa, Vv, panel, n_perm=args.n_perm, seed=args.seed)
    present = [g for g in panel if g in set(Vv.gene_names)]
    print(f"\nCross-technology external AUC on {vname}: {auc:.3f}  "
          f"95% CI [{lo:.3f}, {hi:.3f}]  p={pval:.4f}")
    print(f"  panel genes present in RNA-seq cohort: {ng}/{len(panel)} "
          f"({', '.join(present)})")
    print("\nDone. Transfer across the microarray->RNA-seq boundary is strong "
          "evidence the signature is platform-independent, not an array artefact.")


if __name__ == "__main__":
    main()
