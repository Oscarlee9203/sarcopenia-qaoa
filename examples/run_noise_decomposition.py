"""
Audit 2 -- seed noise or test noise? Variance decomposition of external AUC.

Part A (--part subsample): the direct experiment.
  Take the single-run panels of a seed sweep and score them on the LARGE
  validation cohort. Then repeatedly shrink that cohort to the size of the
  SMALL one and ask how widely the same panels spread. If the spread seen in the
  small cohort is typical of what the large cohort gives at the same size, the
  apparent seed instability is test-set noise. A two-way variance-component
  analysis (panel x test draw) quantifies the split at several test sizes.

Part B (--part factorial): which design choice moves external AUC?
  A fully crossed design over candidate-pool size, target panel size k, the
  seed of the relevance estimate, the solver, the solver seed, and the test
  draw; the main-effect share of variance is reported for each.

CPU is enough for the classical solvers; add 'rqaoa' to --solvers with
--backend cudaq on the B200.

Example:
  python examples/run_noise_decomposition.py \
     --disc "GSE1428|Older|Young" \
     --val  "GSE9103|Old sedentary|Young sedentary" \
     --val  "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young" \
     --large GSE28422 --small GSE9103 \
     --panels-json audit_out/landscape/rqaoa_panels.json \
     --part both --solvers exact sa greedy lasso rqaoa --backend cudaq \
     --outdir audit_out/noise
"""

import argparse
import itertools
import json
import os
import time
import warnings

import numpy as np

from sarcopenia_qaoa import audit
from sarcopenia_qaoa.baselines import solve_greedy_mrmr, solve_lasso, solve_simulated_annealing

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


def fmt_range(a):
    a = np.asarray(a, dtype=float)
    return f"{a.min():.3f}-{a.max():.3f} (mean {a.mean():.3f}, SD {a.std(ddof=1):.3f})"


def draw_indices(y, groups, n_case, n_control, R, rng):
    """R subsamples with fixed class counts (independent participants if groups given)."""
    return [audit.stratified_subsample(y, n_case, n_control, rng, groups=groups) for _ in range(R)]


def bootstrap_indices(y, groups, R, rng):
    """R bootstrap resamples at full size (participants resampled if groups given)."""
    out = []
    if groups is None:
        while len(out) < R:
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) == 2:
                out.append(idx)
        return out
    uniq = np.unique(groups)
    members = [np.where(groups == u)[0] for u in uniq]
    while len(out) < R:
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) == 2:
            out.append(idx)
    return out


def auc_matrix(scores, y, draws):
    """AUC of every panel (rows of scores) on every index draw -> (P, R)."""
    return np.column_stack([audit.batched_auc(scores[:, idx], y[idx]) for idx in draws])


def part_subsample(args, A, cohorts, groups, outdir):
    large, small = cohorts[args.large], cohorts[args.small]
    if args.panels_json and os.path.exists(args.panels_json):
        panels = json.load(open(args.panels_json))
        print(f"  {len(panels)} panels from {args.panels_json}")
    elif args.rqaoa_seeds > 0:
        from sarcopenia_qaoa.validation import select_panel
        panels = []
        for s in range(args.rqaoa_seeds):
            t0 = time.time()
            panels.append(select_panel(A, k=args.k, prescreen=args.pool, method="rqaoa",
                                       backend=args.backend, seed=s))
            print(f"    RQAOA seed {s:2d} ({time.time() - t0:5.1f} s): {', '.join(panels[-1])}")
        out = args.panels_json or os.path.join(outdir, "rqaoa_panels.json")
        json.dump(panels, open(out, "w"), indent=1)
        print(f"  saved panels -> {out}")
    else:
        raise SystemExit("Part A needs --panels-json (from a seed sweep) or --rqaoa-seeds N.")

    names = list(A.gene_names)
    Ztr_all = audit.zscore(A.X)
    pos = {g: i for i, g in enumerate(names)}
    absent = sorted({g for pnl in panels for g in pnl if g not in pos})
    if absent:
        raise SystemExit(f"panel gene(s) not shared by all cohorts: {absent}")

    def scores_on(co):
        Zte = audit.zscore(audit.restrict(co.ds, names).X)
        return np.vstack([audit.panel_scores(Ztr_all, A.y, Zte, [pos[g] for g in pnl]) for pnl in panels])

    S_large, S_small = scores_on(large), scores_on(small)
    yL, yS = large.ds.y, small.ds.y
    full_large = audit.batched_auc(S_large, yL)
    full_small = audit.batched_auc(S_small, yS)
    P = len(panels)
    print(f"\n=== Part A: the same {P} single-run panels on two cohorts ===")
    print(f"  {large.name} (n = {len(yL)}): external AUC {fmt_range(full_large)}")
    print(f"  {small.name} (n = {len(yS)}): external AUC {fmt_range(full_small)}")

    rng = np.random.default_rng(args.seed)
    gL = groups.get(large.name)
    unit = "participants" if gL is not None else "samples"
    n_case, n_ctrl = int(yS.sum()), int((yS == 0).sum())
    try:
        draws = draw_indices(yL, gL, n_case, n_ctrl, args.draws, rng)
    except ValueError as e:
        raise SystemExit(f"cannot shrink {large.name} to {n_case}/{n_ctrl}: {e}")
    M = auc_matrix(S_large, yL, draws)                       # (P, R)
    rng_d = M.max(0) - M.min(0)
    sd_d = M.std(0, ddof=1)
    obs_range = float(full_small.max() - full_small.min())
    obs_sd = float(full_small.std(ddof=1))
    res = {
        "panels": panels, "large": large.name, "small": small.name, "unit": unit,
        "full_large": full_large.tolist(), "full_small": full_small.tolist(),
        "subsample_n": [n_case, n_ctrl], "draws": args.draws,
        "observed_small_range": obs_range, "observed_small_sd": obs_sd,
        "subsample_range_median": float(np.median(rng_d)),
        "subsample_range_p2.5_p97.5": [float(np.percentile(rng_d, 2.5)), float(np.percentile(rng_d, 97.5))],
        "subsample_sd_median": float(np.median(sd_d)),
        "pct_draws_range_ge_observed": 100.0 * float(np.mean(rng_d >= obs_range)),
        "pct_draws_sd_ge_observed": 100.0 * float(np.mean(sd_d >= obs_sd)),
        "per_panel_sd_across_draws_mean": float(M.std(1, ddof=1).mean()),
    }
    print(f"\n  Shrinking {large.name} to {n_case} aged / {n_ctrl} young ({args.draws} draws of independent {unit}):")
    print(f"    spread across the {P} panels within one draw: range median {np.median(rng_d):.3f} "
          f"(95% of draws {np.percentile(rng_d, 2.5):.3f}-{np.percentile(rng_d, 97.5):.3f}); "
          f"SD median {np.median(sd_d):.3f}")
    print(f"    observed in {small.name}: range {obs_range:.3f}, SD {obs_sd:.3f} -> "
          f"{res['pct_draws_range_ge_observed']:.0f}% of draws show a range at least this wide")
    print(f"    one fixed panel across draws (test noise alone): mean SD {res['per_panel_sd_across_draws_mean']:.3f}")

    print("\n  Variance components of external AUC (panel x test draw):")
    comps = {}
    sizes = sorted({(n_case, n_ctrl)} | {tuple(int(round(f * c)) for c in (n_case, n_ctrl)) for f in args.scale})
    for nc, nt in sizes:
        try:
            Mx = auc_matrix(S_large, yL, draw_indices(yL, gL, nc, nt, args.draws, rng))
        except ValueError:
            print(f"    n = {nc + nt:3d} ({nc}/{nt}): skipped, not enough independent {unit} in {large.name}")
            continue
        vc = audit.two_way_components(Mx)
        comps[f"{nc + nt}"] = vc
        print(f"    n = {nc + nt:3d} ({nc}/{nt}): between panels {100 * vc['share_panel']:5.1f}%   "
              f"test draw {100 * vc['share_test']:5.1f}%   panel-by-draw {100 * vc['share_residual']:5.1f}%   "
              f"(SD between panels {np.sqrt(vc['panel']):.3f}, test {np.sqrt(vc['test'] + vc['residual']):.3f})")
    Mb = auc_matrix(S_large, yL, bootstrap_indices(yL, gL, args.draws, rng))
    vc = audit.two_way_components(Mb)
    comps[f"{len(yL)}_bootstrap"] = vc
    print(f"    n = {len(yL):3d} (bootstrap of {unit}): between panels {100 * vc['share_panel']:5.1f}%   "
          f"test draw {100 * vc['share_test']:5.1f}%   panel-by-draw {100 * vc['share_residual']:5.1f}%")
    res["variance_components"] = comps
    json.dump(res, open(os.path.join(outdir, "subsample_summary.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(outdir, "subsample_auc.npz"), M=M.astype(np.float32),
                        full_large=full_large, full_small=full_small)

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=200)
        jit = (np.random.default_rng(0).random(P) - 0.5) * 0.25
        a1.scatter(jit, full_large, s=18, color="#0072B2", edgecolor="black", linewidth=0.4)
        a1.scatter(1 + jit, full_small, s=18, color="#E69F00", edgecolor="black", linewidth=0.4)
        a1.set_xticks([0, 1])
        a1.set_xticklabels([f"{large.name}\n(n = {len(yL)})", f"{small.name}\n(n = {len(yS)})"], fontsize=7)
        a1.axhline(0.5, ls="--", lw=0.8, color="#555555")
        a1.set_ylabel("External AUC of single-run panels")
        a1.set_title("a  Same panels, two cohorts", loc="left", fontsize=9, fontweight="bold")
        a2.hist(rng_d, bins=40, color="#9AA0A6")
        a2.axvline(obs_range, color="#E69F00", lw=2, label=f"observed in {small.name}")
        a2.axvline(float(full_large.max() - full_large.min()), color="#0072B2", lw=2,
                   label=f"{large.name} at full size")
        a2.set_xlabel(f"AUC range across panels, {large.name} shrunk to n = {n_case + n_ctrl}")
        a2.set_ylabel("Draws")
        a2.legend(fontsize=6.5, frameon=False)
        a2.set_title("b  Spread at the small cohort's size", loc="left", fontsize=9, fontweight="bold")
        keys = [k for k in comps]
        bottom = np.zeros(len(keys))
        for lab, col, key in (("between panels", "#0072B2", "share_panel"), ("test draw", "#E69F00", "share_test"),
                              ("panel-by-draw", "#9AA0A6", "share_residual")):
            vals = np.array([100 * comps[k][key] for k in keys])
            a3.bar(range(len(keys)), vals, bottom=bottom, color=col, edgecolor="black", linewidth=0.5, label=lab)
            bottom += vals
        a3.set_xticks(range(len(keys)))
        a3.set_xticklabels([k.replace("_bootstrap", "\n(bootstrap)") for k in keys], fontsize=7)
        a3.set_xlabel("Test-set size")
        a3.set_ylabel("Share of variance in external AUC (%)")
        a3.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
        a3.set_title("c  Where the variance comes from", loc="left", fontsize=9, fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"subsample.{ext}"))
        print(f"  figure -> {os.path.join(outdir, 'subsample.png')}")
    return res


def solve(solver, qubo, rel, red, cand_ds, k, seed, backend):
    if solver == "exact":
        return audit.exact_qubo_minimum(qubo)[0]
    if solver == "sa":
        return np.asarray(solve_simulated_annealing(qubo, seed=seed)[0])
    if solver == "greedy":
        return np.asarray(solve_greedy_mrmr(rel, red, k))
    if solver == "lasso":
        return np.asarray(solve_lasso(cand_ds.X, cand_ds.y, k, seed=seed))
    if solver == "rqaoa":
        from sarcopenia_qaoa.rqaoa import solve_rqaoa
        return np.asarray(solve_rqaoa(qubo, backend=backend, seed=seed)[0])
    raise ValueError(solver)


def part_factorial(args, A, cohorts, groups, outdir):
    STOCH = {"sa", "rqaoa"}
    names = list(A.gene_names)
    pos = {g: i for i, g in enumerate(names)}
    Ztr_all = audit.zscore(A.X)
    tests = {nm: (audit.zscore(audit.restrict(co.ds, names).X), co.ds.y) for nm, co in cohorts.items()}
    rng = np.random.default_rng(args.seed)
    draws = {nm: bootstrap_indices(y, groups.get(nm), args.test_draws, rng) for nm, (_, y) in tests.items()}

    design = list(itertools.product(args.pools, args.ks, range(args.mi_seeds), args.solvers,
                                    range(args.solver_seeds)))
    print(f"\n=== Part B: factorial design, {len(design)} selections x {args.test_draws} test draws ===")
    cache_q, cache_sel, runs = {}, {}, []
    t0 = time.time()
    for pool, k, mi, solver, ss in design:
        if (pool, k, mi) not in cache_q:
            cache_q[(pool, k, mi)] = audit.pool_qubo(A, n_pool=pool, k=k, mi_seed=mi)
        cand_ds, rel, red, qubo = cache_q[(pool, k, mi)]
        key = (pool, k, mi, solver, ss if solver in STOCH else 0)
        if key not in cache_sel:
            ts = time.time()
            x = solve(solver, qubo, rel, red, cand_ds, k, ss, args.backend)
            genes = [cand_ds.gene_names[i] for i in np.where(np.asarray(x) == 1)[0]]
            cache_sel[key] = (genes, float(qubo.energy(np.asarray(x, dtype=float))), time.time() - ts)
            if solver == "rqaoa":
                print(f"    rqaoa pool {pool} k {k} seed {ss}: {cache_sel[key][2]:.1f} s")
        genes, energy, secs = cache_sel[key]
        row = {"pool": pool, "k": k, "mi_seed": mi, "solver": solver, "solver_seed": ss,
               "n_genes": len(genes), "energy": energy, "genes": " ".join(genes)}
        if not genes:
            raise SystemExit(f"{solver} returned an empty panel (pool {pool}, k {k})")
        idx = [pos[g] for g in genes]
        row["_scores"] = {nm: audit.panel_scores(Ztr_all, A.y, Zt, idx) for nm, (Zt, _) in tests.items()}
        for nm, (_, y) in tests.items():
            row[f"auc_{nm}"] = audit.auc(y, row["_scores"][nm])
        runs.append(row)
    print(f"  selections done in {time.time() - t0:.0f} s "
          f"({len(cache_sel)} distinct solver calls)")

    out = {"design": {"pools": args.pools, "ks": args.ks, "mi_seeds": args.mi_seeds,
                      "solvers": args.solvers, "solver_seeds": args.solver_seeds,
                      "test_draws": args.test_draws}, "cohorts": {}}
    R = args.test_draws
    for nm, (_, y) in tests.items():
        S = np.vstack([r["_scores"][nm] for r in runs])
        M = auc_matrix(S, y, draws[nm])                      # (runs, R)
        flat = M.ravel()
        rep = lambda key: np.repeat(np.array([r[key] for r in runs]), R)
        factors = {"candidate-pool size": rep("pool"), "target panel size k": rep("k"),
                   "relevance-estimate seed": rep("mi_seed"), "solver": rep("solver"),
                   "solver seed": rep("solver_seed"), "test draw": np.tile(np.arange(R), len(runs))}
        sh = audit.variance_shares(flat, factors)
        unit = "participants" if groups.get(nm) is not None else "samples"
        print(f"\n  {nm} (n = {len(y)}, bootstrap of {unit}): share of variance in external AUC")
        for f in list(factors) + ["interaction"]:
            print(f"    {f:<26s} {100 * sh[f]:6.2f}%")
        co = {"shares": {k: v for k, v in sh.items() if not k.startswith("_")}, "by_solver": {}, "pairwise": {}}
        solver_arr = np.array([r["solver"] for r in runs])
        means = {s: M[solver_arr == s].mean(0) for s in args.solvers}          # per draw
        for s in args.solvers:
            pt = np.array([r[f"auc_{nm}"] for r in runs if r["solver"] == s])
            co["by_solver"][s] = {"mean": float(pt.mean()), "sd": float(pt.std(ddof=1)) if len(pt) > 1 else 0.0,
                                  "min": float(pt.min()), "max": float(pt.max())}
            print(f"    {s:<7s} AUC over the design: mean {pt.mean():.3f}, range {pt.min():.3f}-{pt.max():.3f}")
        for s1, s2 in itertools.combinations(args.solvers, 2):
            d = means[s1] - means[s2]
            lo, hi = np.percentile(d, [2.5, 97.5])
            co["pairwise"][f"{s1}-{s2}"] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)]}
            print(f"    {s1} minus {s2}: {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
        out["cohorts"][nm] = co
    import csv
    cols = [c for c in runs[0] if not c.startswith("_")]
    with open(os.path.join(outdir, "factorial_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows([{c: r[c] for c in cols} for r in runs])
    json.dump(out, open(os.path.join(outdir, "factorial_summary.json"), "w"), indent=1)

    if not args.no_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labs = ["test draw", "candidate-pool size", "target panel size k", "solver", "solver seed",
                "relevance-estimate seed", "interaction"]
        fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
        w = 0.8 / len(tests)
        for j, nm in enumerate(tests):
            vals = [100 * out["cohorts"][nm]["shares"][l] for l in labs]
            ax.barh(np.arange(len(labs)) + j * w, vals, height=w, edgecolor="black", linewidth=0.5,
                    color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"][j % 4],
                    label=f"{nm} (n = {len(tests[nm][1])})")
        ax.set_yticks(np.arange(len(labs)) + w * (len(tests) - 1) / 2)
        ax.set_yticklabels(labs, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Share of variance in external AUC (%)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"factorial.{ext}"))
        print(f"  figure -> {os.path.join(outdir, 'factorial.png')}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Seed noise or test noise? Variance decomposition")
    ap.add_argument("--disc", required=True)
    ap.add_argument("--val", action="append", required=True)
    ap.add_argument("--part", default="both", choices=["subsample", "factorial", "both"])
    ap.add_argument("--large", default=None, help="name of the large validation cohort (Part A)")
    ap.add_argument("--small", default=None, help="name of the small validation cohort (Part A)")
    ap.add_argument("--panels-json", default=None)
    ap.add_argument("--rqaoa-seeds", type=int, default=0)
    ap.add_argument("--pool", type=int, default=24)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--scale", type=float, nargs="*", default=[1.5, 2.0],
                    help="extra test sizes for the variance components, as multiples of the small cohort")
    ap.add_argument("--pools", type=int, nargs="+", default=[16, 20, 24, 28])
    ap.add_argument("--ks", type=int, nargs="+", default=[6, 8, 10])
    ap.add_argument("--mi-seeds", type=int, default=2)
    ap.add_argument("--solvers", nargs="+", default=["exact", "sa", "greedy", "lasso"],
                    choices=["exact", "sa", "greedy", "lasso", "rqaoa"])
    ap.add_argument("--solver-seeds", type=int, default=5)
    ap.add_argument("--test-draws", type=int, default=500)
    ap.add_argument("--backend", default="cudaq", choices=["auto", "numpy", "cudaq"])
    ap.add_argument("--unit", default="auto", choices=["auto", "sample"],
                    help="'auto' resamples participants where they can be identified")
    ap.add_argument("--subject-regex", default=None)
    ap.add_argument("--map-csv", default=None, help="sample,participant mapping for the large cohort")
    ap.add_argument("--infer-pairs", action="store_true")
    ap.add_argument("--no-gene-map", action="store_true")
    ap.add_argument("--destdir", default="./geo_cache")
    ap.add_argument("--outdir", default="audit_out/noise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    gm = not args.no_gene_map

    print("Loading cohorts ...")
    disc = audit.load_from_spec(args.disc, args.destdir, gm)
    vals = [audit.load_from_spec(v, args.destdir, gm) for v in args.val]
    cohorts = {v.name: v for v in vals}
    space = audit.shared_genes([disc.ds] + [v.ds for v in vals])
    A = audit.restrict(disc.ds, space)
    print(f"  {len(space)} genes shared by all cohorts")

    groups = {}
    if args.unit == "auto":
        print("Identifying repeated participants ...")
        for v in vals:
            print(f"  {v.name}:")
            ids, how = audit.resolve_participants(
                v, subject_regex=args.subject_regex,
                map_csv=args.map_csv if v.name == (args.large or v.name) else None,
                infer_pairs=args.infer_pairs)
            groups[v.name] = ids
            print(f"    -> {'resampling ' + str(len(np.unique(ids))) + ' participants' if ids is not None else 'treated as independent samples'}")

    if args.part in ("subsample", "both"):
        if not (args.large and args.small):
            sized = sorted(vals, key=lambda v: v.ds.n_samples)
            args.small, args.large = sized[0].name, sized[-1].name
        part_subsample(args, A, cohorts, groups, args.outdir)
    if args.part in ("factorial", "both"):
        part_factorial(args, A, cohorts, groups, args.outdir)
    print(f"\nOutputs in {args.outdir}")


if __name__ == "__main__":
    main()
