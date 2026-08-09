"""
Robustness sweep (reviewer-proofing): show that the RQAOA discovery panel and
its external AUC are NOT an artefact of a lucky random seed or a single choice of
QUBO hyperparameters.

Two parts:
  [A] Seed stability   — re-run RQAOA at the primary config across many seeds;
                         report the external-AUC distribution and how often each
                         gene is re-selected (HOXB2 in particular).
  [B] Hyperparameter   — vary panel size k, prescreen width, and the
      stability       relevance/redundancy weight ratio (alpha:beta); report the
                         external-AUC distribution across the grid.

A tight AUC distribution and a stable consensus panel => the result is robust.

Example (discovery GSE1428, validation GSE9103):
  python examples/run_seed_sweep.py \
     --gse-a GSE1428 --case-a Older --control-a Young \
     --gse-b GSE9103 --case-b "Old sedentary" --control-b "Young sedentary" \
     --k 7 --prescreen 24 --backend cudaq --seeds 10 --hp
"""

import argparse
from collections import Counter

import numpy as np

from sarcopenia_qaoa.data_real import (
    download_geo_matrix, series_platform_id, load_gpl_probe2gene, load_geo_series,
)
from sarcopenia_qaoa.validation import align_by_gene, select_panel, external_auc


def load_geo_genes(gse, case, control, destdir, log_transform=False):
    matrix = download_geo_matrix(gse, destdir=destdir)
    gpl = series_platform_id(matrix)
    p2g = load_gpl_probe2gene(gpl, destdir=destdir)
    ds = load_geo_series(gse_id=gse, matrix_path=matrix, case_values=case,
                         control_values=control, probe2gene=p2g, log_transform=log_transform)
    print(f"  {gse} ({gpl}): {ds.n_samples} samples x {ds.n_genes} genes "
          f"({int(ds.y.sum())} case / {int((ds.y == 0).sum())} control)")
    return ds


def summarize(name, aucs, panels, highlight="HOXB2"):
    aucs = np.asarray(aucs, dtype=float)
    n = len(aucs)
    freq = Counter()
    for pnl in panels:
        for g in pnl:
            freq[g] += 1
    print(f"\n== {name} ({n} runs) ==")
    print(f"   External AUC: mean {aucs.mean():.3f}  sd {aucs.std(ddof=1):.3f}  "
          f"median {np.median(aucs):.3f}  min {aucs.min():.3f}  max {aucs.max():.3f}")
    consensus = [g for g, c in freq.most_common() if c / n >= 0.5]
    print(f"   Consensus panel (re-selected in >=50% of runs): "
          f"{', '.join(consensus) if consensus else '(none)'}")
    print("   Top re-selected genes:")
    for g, c in freq.most_common(10):
        star = f"   <- {highlight}" if g == highlight else ""
        print(f"     {g:<12}{100*c/n:5.0f}%{star}")
    if highlight in freq:
        print(f"   {highlight}: re-selected in {100*freq[highlight]/n:.0f}% of runs")
    else:
        print(f"   {highlight}: not selected in any run")
    return freq


def main():
    ap = argparse.ArgumentParser(description="Seed / hyperparameter robustness sweep")
    ap.add_argument("--gse-a", required=True); ap.add_argument("--case-a", nargs="+", required=True)
    ap.add_argument("--control-a", nargs="+", required=True)
    ap.add_argument("--gse-b", required=True); ap.add_argument("--case-b", nargs="+", required=True)
    ap.add_argument("--control-b", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=7); ap.add_argument("--prescreen", type=int, default=24)
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--seeds", type=int, default=10, help="number of seeds for part A")
    ap.add_argument("--hp", action="store_true", help="also run part B (hyperparameter grid)")
    ap.add_argument("--destdir", default="./geo_cache")
    args = ap.parse_args()

    print("Loading cohorts (gene-level) ...")
    A = load_geo_genes(args.gse_a, args.case_a, args.control_a, args.destdir)
    B = load_geo_genes(args.gse_b, args.case_b, args.control_b, args.destdir)
    A, B = align_by_gene(A, B)
    print(f"  aligned on {A.n_genes} shared genes")

    # ---- Part A: seed stability at the primary config ----
    print(f"\n[A] Seed stability: k={args.k}, prescreen={args.prescreen}, "
          f"{args.seeds} seeds (RQAOA)")
    aucsA, panelsA = [], []
    for s in range(args.seeds):
        panel = select_panel(A, k=args.k, prescreen=args.prescreen, method="rqaoa",
                             backend=args.backend, seed=s)
        auc, _ = external_auc(A, B, panel, seed=s)
        aucsA.append(auc); panelsA.append(panel)
        print(f"   seed {s:2d}: AUC {auc:.3f}  panel: {', '.join(panel)}")
    summarize("Seed stability", aucsA, panelsA)

    # ---- Part B: hyperparameter grid ----
    if args.hp:
        print("\n[B] Hyperparameter stability grid (RQAOA)")
        ks = sorted({max(3, args.k - 1), args.k, args.k + 1})
        pres = sorted({max(args.k + 2, args.prescreen - 4), args.prescreen, args.prescreen + 4})
        ab = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]   # relevance:redundancy weight ratios
        aucsB, panelsB = [], []
        for kk in ks:
            for pp in pres:
                for (al, be) in ab:
                    panel = select_panel(A, k=kk, prescreen=pp, method="rqaoa",
                                         backend=args.backend, seed=0, alpha=al, beta=be)
                    auc, _ = external_auc(A, B, panel, seed=0)
                    aucsB.append(auc); panelsB.append(panel)
                    print(f"   k={kk} prescreen={pp} a:b={al:.0f}:{be:.0f}  "
                          f"AUC {auc:.3f}  ({len(panel)} genes)")
        summarize("Hyperparameter stability", aucsB, panelsB)

    print("\nDone. A tight AUC spread + a stable consensus panel (esp. HOXB2) "
          "demonstrate the result is not seed- or hyperparameter-cherry-picked.")


if __name__ == "__main__":
    main()
