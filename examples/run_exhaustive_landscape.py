"""
Audit 1 -- exhaustive landscape of the candidate pool.

For the candidate pool that the QUBO sees (default 24 genes), this script
enumerates EVERY panel of the requested sizes, computes its QUBO energy and its
external AUC in each validation cohort, and reports where each solver's answer
sits in that complete distribution. It answers two questions exactly instead of
by sampling:

  * Does a lower QUBO energy predict a higher external AUC?
  * Is the exact optimum / RQAOA / consensus panel better than a typical panel
    drawn from the same pool?

No GPU is needed (about a minute for 2.6 million panels). RQAOA panels can be
supplied from an earlier seed sweep (--rqaoa-panels) or generated here on the
B200 (--rqaoa-seeds 20 --backend cudaq).

Example:
  python examples/run_exhaustive_landscape.py \
     --disc "GSE1428|Older|Young" \
     --val  "GSE9103|Old sedentary|Young sedentary" \
     --val  "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young" \
     --pool 24 --k 8 --sizes 5 6 7 8 9 \
     --panel consensus=HOXB2,FZD1,FZD2,WNT11,GADD45G,NDN \
     --rqaoa-seeds 20 --backend cudaq \
     --outdir audit_out/landscape
"""

import argparse
import json
import os
import time
import warnings

import numpy as np

from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso, solve_simulated_annealing


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def pct_leq(arr, v):
    """Percentage of entries <= v."""
    return 100.0 * float(np.mean(arr <= v + 1e-12))


def main():
    ap = argparse.ArgumentParser(description="Exhaustive energy-vs-generalisation landscape")
    ap.add_argument("--disc", required=True, help="'GSE|case,...|control,...[|matrix]'")
    ap.add_argument("--val", action="append", required=True, help="validation cohort spec (repeatable)")
    ap.add_argument("--pool", type=int, default=24)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--panel", action="append", default=[], help="name=G1,G2,... (repeatable)")
    ap.add_argument("--rqaoa-panels", default=None, help="JSON list of gene lists from a seed sweep")
    ap.add_argument("--rqaoa-seeds", type=int, default=0, help="run RQAOA for this many seeds")
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--sa-seeds", type=int, default=20)
    ap.add_argument("--pool-align", default="all", choices=["all", "first"],
                    help="prescreen on genes shared with all validation cohorts, or the first only")
    ap.add_argument("--verify", type=int, default=200, help="panels re-fitted with scikit-learn as a check")
    ap.add_argument("--no-gene-map", action="store_true", help="matrices are already gene-level")
    ap.add_argument("--destdir", default="./geo_cache")
    ap.add_argument("--outdir", default="audit_out/landscape")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    gm = not args.no_gene_map

    print("Loading cohorts ...")
    disc = audit.load_from_spec(args.disc, args.destdir, gm)
    vals = [audit.load_from_spec(v, args.destdir, gm) for v in args.val]
    space = audit.shared_genes([disc.ds] + [v.ds for v in (vals if args.pool_align == "all" else vals[:1])])
    A = audit.restrict(disc.ds, space)
    print(f"  prescreening on {len(space)} shared genes")

    cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=args.pool, k=args.k,
                                              alpha=args.alpha, beta=args.beta, mi_seed=0)
    cand = list(cand_ds.gene_names)
    n = len(cand)
    print(f"  candidate pool ({n}): {', '.join(cand)}")
    rel1 = audit.pool_qubo(A, n_pool=args.pool, k=args.k, mi_seed=1)[1]
    print(f"  relevance estimate, seed 0 vs seed 1: max |difference| = "
          f"{float(np.abs(rel - rel1).max()):.2e} (relevance range {rel.min():.3f}-{rel.max():.3f})")

    Ztr = audit.zscore(audit.restrict(A, cand).X)
    ytr = A.y
    tests = []
    for v in vals:
        try:
            tests.append((audit.zscore(audit.restrict(v.ds, cand).X), v.ds.y))
        except KeyError as e:
            raise SystemExit(f"{v.name}: {e}. Re-run with --pool-align all.")

    # ---- reference panels -------------------------------------------------
    refs = []   # dicts: name, genes

    def add_ref(name, genes):
        refs.append({"name": name, "genes": list(genes)})

    x_exact, e_exact = audit.exact_qubo_minimum(qubo)
    add_ref("exact optimum", [cand[i] for i in np.where(x_exact == 1)[0]])
    print(f"  certified QUBO minimum over all 2^{n} subsets: energy {e_exact:.4f}, "
          f"{int(x_exact.sum())} genes")
    sa_seen = {}
    for s in range(args.sa_seeds):
        x, _ = solve_simulated_annealing(qubo, seed=s)
        sa_seen.setdefault(tuple(np.where(np.asarray(x) == 1)[0]), []).append(s)
    for j, (idx, seeds) in enumerate(sorted(sa_seen.items(), key=lambda kv: -len(kv[1]))):
        add_ref(f"sim. annealing #{j + 1} ({len(seeds)}/{args.sa_seeds} seeds)", [cand[i] for i in idx])
    add_ref("greedy mRMR", [cand[i] for i in np.where(solve_greedy_mrmr(rel, red, args.k) == 1)[0]])
    try:
        add_ref("LASSO", [cand[i] for i in np.where(np.asarray(solve_lasso(cand_ds.X, cand_ds.y, args.k)) == 1)[0]])
    except Exception as e:                                   # pragma: no cover
        print(f"  (LASSO baseline skipped: {e})")
    for spec in args.panel:
        name, genes = spec.split("=", 1)
        add_ref(name.strip(), [g.strip() for g in genes.split(",") if g.strip()])

    rq_panels = []
    if args.rqaoa_panels and os.path.exists(args.rqaoa_panels):
        rq_panels = json.load(open(args.rqaoa_panels))
        print(f"  loaded {len(rq_panels)} RQAOA panels from {args.rqaoa_panels}")
    elif args.rqaoa_seeds > 0:
        from sarcopenia_qaoa.validation import select_panel
        print(f"  running RQAOA for {args.rqaoa_seeds} seeds (backend {args.backend}) ...")
        try:
            for s in range(args.rqaoa_seeds):
                t0 = time.time()
                pnl = select_panel(A, k=args.k, prescreen=args.pool, method="rqaoa", backend=args.backend,
                                   seed=s, alpha=args.alpha, beta=args.beta)
                rq_panels.append(pnl)
                print(f"    seed {s:2d} ({time.time() - t0:5.1f} s): {', '.join(pnl)}")
        except Exception as e:
            print(f"  RQAOA could not run ({type(e).__name__}: {str(e)[:200]}).")
            print("  Continuing without RQAOA panels; check the GPU (nvidia-smi) and re-run to add them.")
            rq_panels = []
        if rq_panels:
            out = args.rqaoa_panels or os.path.join(args.outdir, "rqaoa_panels.json")
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            json.dump(rq_panels, open(out, "w"), indent=1)
            print(f"  saved RQAOA panels -> {out}")
    for s, pnl in enumerate(rq_panels):
        add_ref(f"RQAOA seed {s}", pnl)
    if rq_panels:
        from collections import Counter
        freq = Counter(g for pnl in rq_panels for g in set(pnl))
        cons = [g for g, c in freq.most_common() if c / len(rq_panels) >= 0.5]
        add_ref("RQAOA consensus (>=50% of seeds)", cons)
        print(f"  RQAOA consensus: {', '.join(cons)}  |  genes ever selected: {len(freq)}")

    # ---- enumerate everything --------------------------------------------
    sizes = sorted(set(args.sizes))
    store = {}
    t0 = time.time()
    for s in sizes:
        combos = audit.enumerate_panels(n, s)
        en = audit.qubo_energies(qubo, combos)
        tr, te, bad = audit.landscape(Ztr, ytr, tests, combos)
        store[s] = {"combos": combos, "energy": en, "train": tr, "test": te}
        print(f"  size {s}: {len(combos):>9,d} panels  (fits not converged: {bad})  "
              f"[{time.time() - t0:.0f} s elapsed]")
    all_energy = np.concatenate([store[s]["energy"] for s in sizes])
    all_size = np.concatenate([np.full(len(store[s]["energy"]), s, dtype=np.uint8) for s in sizes])
    all_test = [np.concatenate([store[s]["test"][j] for s in sizes]) for j in range(len(vals))]
    all_train = np.concatenate([store[s]["train"] for s in sizes])
    all_mask = np.concatenate([audit.panel_masks(store[s]["combos"]) for s in sizes]).astype(np.uint32)
    print(f"  total {len(all_energy):,d} panels enumerated")

    if args.verify > 0:
        rng = np.random.default_rng(0)
        s = sizes[len(sizes) // 2]
        pick = rng.choice(len(store[s]["combos"]), min(args.verify, len(store[s]["combos"])), replace=False)
        worst = 0.0
        for i in pick:
            idx = store[s]["combos"][i].astype(int)
            for j, (Zt, yt) in enumerate(tests):
                ref = audit.auc(yt, audit.panel_scores(Ztr, ytr, Zt, idx))
                worst = max(worst, abs(ref - float(store[s]["test"][j][i])))
        step = max(1.0 / (int(yt.sum()) * int((yt == 0).sum())) for _, yt in tests)
        print(f"  check against scikit-learn on {len(pick)} panels: max |AUC difference| = {worst:.4f} "
              f"(one swapped pair = {step:.4f}; scikit-learn stops at a looser tolerance)")

    # ---- statistics --------------------------------------------------------
    from scipy.stats import spearmanr
    summary = {"candidates": cand, "k": args.k, "pool": n, "sizes": sizes,
               "n_panels": int(len(all_energy)), "exact_energy": e_exact,
               "exact_size": int(x_exact.sum()), "cohorts": {}}
    print("\n=== Does QUBO energy predict external AUC? ===")
    for j, v in enumerate(vals):
        a = all_test[j]
        rho = float(spearmanr(all_energy, a)[0])
        co = {"n_samples": int(v.ds.n_samples), "spearman_energy_auc_all": rho, "by_size": {}}
        order = np.argsort(all_energy)
        top1 = order[:max(1, len(order) // 100)]
        top10 = order[:max(1, len(order) // 10)]
        co.update(auc_mean_all=float(a.mean()), auc_median_all=float(np.median(a)),
                  auc_p05=float(np.percentile(a, 5)), auc_p95=float(np.percentile(a, 95)),
                  auc_max=float(a.max()), auc_mean_lowest_energy_1pct=float(a[top1].mean()),
                  auc_mean_lowest_energy_10pct=float(a[top10].mean()))
        print(f"  {v.name} (n = {v.ds.n_samples}): Spearman(energy, AUC) = {rho:+.3f}  "
              f"| all panels: mean {a.mean():.3f}, median {np.median(a):.3f}, "
              f"5-95% {np.percentile(a, 5):.3f}-{np.percentile(a, 95):.3f}, max {a.max():.3f}")
        print(f"      mean AUC of the lowest-energy 1% of panels: {a[top1].mean():.3f}; "
              f"lowest-energy 10%: {a[top10].mean():.3f}")
        for s in sizes:
            m = all_size == s
            r = float(spearmanr(all_energy[m], a[m])[0])
            co["by_size"][str(s)] = {"n": int(m.sum()), "spearman": r, "auc_mean": float(a[m].mean()),
                                     "auc_p95": float(np.percentile(a[m], 95))}
            print(f"      size {s}: rho = {r:+.3f}, mean AUC {a[m].mean():.3f}, "
                  f"95th percentile {np.percentile(a[m], 95):.3f}")
        summary["cohorts"][v.name] = co

    print("\n=== Where do the solvers sit in the complete distribution? ===")
    pos = {g: i for i, g in enumerate(cand)}
    rows = []
    for r in refs:
        genes = r["genes"]
        inside = [g for g in genes if g in pos]
        row = {"name": r["name"], "size": len(genes), "genes": " ".join(genes),
               "in_pool": len(inside) == len(genes)}
        if row["in_pool"] and genes:
            idx = np.array(sorted(pos[g] for g in genes))
            e = float(audit.qubo_energies(qubo, idx[None, :].astype(np.int16))[0])
            row["energy"] = e
            row["energy_pct_all"] = pct_leq(all_energy, e)
            same = all_size == len(idx)
            if same.any():
                row["energy_pct_same_size"] = pct_leq(all_energy[same], e)
            for j, v in enumerate(vals):
                a = audit.auc(tests[j][1], audit.panel_scores(Ztr, ytr, tests[j][0], idx, exact=True))
                row[f"auc_{v.name}"] = a
                row[f"auc_sklearn_{v.name}"] = audit.auc(
                    tests[j][1], audit.panel_scores(Ztr, ytr, tests[j][0], idx))
                row[f"auc_pct_all_{v.name}"] = pct_leq(all_test[j], a)
                if same.any():
                    row[f"auc_pct_same_size_{v.name}"] = pct_leq(all_test[j][same], a)
        rows.append(row)
        if row["in_pool"] and genes:
            aucs = "  ".join(f"{v.name}: {row[f'auc_{v.name}']:.3f} (pct {row[f'auc_pct_all_{v.name}']:.0f})"
                             for v in vals)
            print(f"  {r['name']:<34s} {len(genes)} genes  energy {row['energy']:+.3f} "
                  f"(lowest {row['energy_pct_all']:.2f}%)  {aucs}")
        else:
            print(f"  {r['name']:<34s} has gene(s) outside the candidate pool: "
                  f"{[g for g in genes if g not in pos]}")
    print("  'pct' = percentage of all enumerated panels with AUC at or below this panel's AUC.")

    import csv
    keys = sorted({k for row in rows for k in row}, key=lambda k: (k not in ("name", "size"), k))
    with open(os.path.join(args.outdir, "reference_panels.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary["reference_panels"] = rows
    json.dump(summary, open(os.path.join(args.outdir, "summary.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.outdir, "landscape.npz"), mask=all_mask, size=all_size,
                        energy=all_energy.astype(np.float32), train_auc=all_train,
                        candidates=np.array(cand),
                        **{f"auc_{v.name}": all_test[j] for j, v in enumerate(vals)})

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        marks = {"exact optimum": ("*", "#D55E00"), "greedy mRMR": ("s", "#009E73"),
                 "LASSO": ("D", "#CC79A7")}
        fig, axes = plt.subplots(len(vals), 2, figsize=(9.6, 3.6 * len(vals)), dpi=200, squeeze=False)
        for j, v in enumerate(vals):
            ax = axes[j][0]
            hb = ax.hexbin(all_energy, all_test[j], gridsize=70, bins="log", cmap="Greys", mincnt=1)
            fig.colorbar(hb, ax=ax, label="panels (log scale)")
            axh = axes[j][1]
            axh.hist(all_test[j], bins=80, color="#9AA0A6")
            for row in rows:
                if not row.get("in_pool") or "energy" not in row:
                    continue
                nm = row["name"]
                if nm.startswith("RQAOA seed"):
                    mk, col, lab = "o", "#0072B2", "RQAOA seeds"
                elif nm.startswith("sim. annealing"):
                    mk, col, lab = "^", "#E69F00", "simulated annealing"
                elif nm in marks:
                    (mk, col), lab = marks[nm], nm
                else:
                    mk, col, lab = "P", "#56B4E9", nm
                have = ax.get_legend_handles_labels()[1]
                ax.scatter(row["energy"], row[f"auc_{v.name}"], marker=mk, s=46 if mk != "*" else 150,
                           color=col, edgecolor="black", linewidth=0.5, zorder=5,
                           label=None if lab in have else lab)
                if not nm.startswith("RQAOA seed"):
                    axh.axvline(row[f"auc_{v.name}"], color=col, lw=1.4)
            ax.axhline(0.5, ls="--", lw=0.8, color="#555555")
            ax.set_xlabel("QUBO energy (lower is better)")
            ax.set_ylabel(f"External AUC, {v.name} (n = {v.ds.n_samples})")
            rho = summary["cohorts"][v.name]["spearman_energy_auc_all"]
            ax.set_title(f"All {len(all_energy):,d} panels; Spearman rho = {rho:+.2f}", fontsize=9, loc="left")
            ax.legend(fontsize=6.5, frameon=True, framealpha=0.85, loc="upper right")
            axh.set_xlabel(f"External AUC, {v.name}")
            axh.set_ylabel("Number of panels")
            axh.set_title("Solver answers (vertical lines) in the full distribution", fontsize=9, loc="left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.outdir, f"landscape.{ext}"))
        print(f"\nFigure -> {os.path.join(args.outdir, 'landscape.png')}")
    print(f"Outputs in {args.outdir}: summary.json, reference_panels.csv, landscape.npz")


if __name__ == "__main__":
    main()
