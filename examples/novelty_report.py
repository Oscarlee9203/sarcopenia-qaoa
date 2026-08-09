"""
Score literature novelty of a candidate gene panel against a disease term.

    python examples/novelty_report.py --genes FZD1 FZD2 GADD45G HOXB2 MLF1 WNT11
    python examples/novelty_report.py --genes ... --disease sarcopenia --out novelty.csv

Uses PubMed (NCBI E-utilities) over HTTPS. If eutils is blocked, add --offline to
flag against a curated known-sarcopenia-gene set instead.
"""

import argparse
import csv

from sarcopenia_qaoa.novelty import score_gene_novelty, offline_novelty, format_novelty


def main():
    ap = argparse.ArgumentParser(description="Gene literature-novelty scoring")
    ap.add_argument("--genes", nargs="+", required=True)
    ap.add_argument("--disease", default="sarcopenia")
    ap.add_argument("--novel-threshold", type=int, default=2)
    ap.add_argument("--offline", action="store_true", help="use curated known-gene set (no network)")
    ap.add_argument("--api-key", default=None, help="NCBI API key (raises the rate limit)")
    ap.add_argument("--out", default=None, help="write the table to CSV")
    args = ap.parse_args()

    if args.offline:
        rows = offline_novelty(args.genes)
    else:
        try:
            rows = score_gene_novelty(args.genes, disease=args.disease,
                                      novel_threshold=args.novel_threshold,
                                      api_key=args.api_key)
        except Exception as e:
            print(f"PubMed query failed ({type(e).__name__}: {e}); falling back to --offline.\n")
            rows = offline_novelty(args.genes)

    print(format_novelty(rows, disease=args.disease))

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["gene", "gene_hits", "disease_hits", "novel"])
            w.writeheader()
            for r in rows:
                w.writerow(r.as_dict())
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
