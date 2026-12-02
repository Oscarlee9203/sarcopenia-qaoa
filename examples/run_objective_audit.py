"""Audit 4 -- is the QUBO objective calibrated? Per-gene transfer and a sweep of
the redundancy weight (beta), re-scoring the saved exhaustive landscape."""
import os, warnings
import numpy as np
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
from sarcopenia_qaoa import audit
from sarcopenia_qaoa.qubo import build_mrmr_qubo

O = os.environ.get("OUT", "audit_out")
gm = os.environ.get("GENEMAP", "1") == "1"
K = 8
disc = audit.load_from_spec(os.environ["D"], gene_map=gm)
vals = [audit.load_from_spec(os.environ[k], gene_map=gm) for k in ("S", "L")]
A = audit.restrict(disc.ds, audit.shared_genes([disc.ds] + [v.ds for v in vals]))
cand_ds, rel, red, qubo = audit.pool_qubo(A, n_pool=24, k=K)
cand = list(cand_ds.gene_names)
n = len(cand)
Ztr, ytr = audit.zscore(audit.restrict(A, cand).X), A.y
tests = [(audit.zscore(audit.restrict(v.ds, cand).X), v.ds.y) for v in vals]
Z = np.load(f"{O}/landscape/landscape.npz")
assert list(Z["candidates"]) == cand, "candidate pool differs from the saved landscape"
size = Z["size"]
sizes = sorted(int(s) for s in set(size))
combos = [audit.enumerate_panels(n, s) for s in sizes]
assert (np.concatenate([audit.panel_masks(c) for c in combos]).astype(np.uint32) == Z["mask"]).all()
aucs = [Z[f"auc_{v.name}"] for v in vals]

reln = rel / rel.max()
redn = red / red.max()
mean_red = redn.sum(1) / (n - 1)
single = np.arange(n)[:, None].astype(np.int16)
W, _ = audit.batched_logreg(Ztr, ytr, single)
one = [audit.batched_auc(audit.batched_scores(Zt, single, W), yt) for Zt, yt in tests]
x1 = audit.exact_qubo_minimum(qubo)[0]
m6 = size == 6
delta = []
for a in aucs:
    d = []
    for i in range(n):
        has = ((Z["mask"][m6] >> np.uint32(i)) & 1).astype(bool)
        d.append(a[m6][has].mean() - a[m6][~has].mean())
    delta.append(np.array(d))
print("\n=== Per-gene transfer (sorted by relevance in the discovery cohort) ===")
print("  relev./redund. = terms of the QUBO (scaled 0-1; redund. = mean |r| with the other 23 genes)")
print("  alone = external AUC of the gene by itself (<0.5: direction reversed); effect = mean AUC of")
print("  6-gene panels with the gene minus panels without it; opt = in the QUBO optimum at beta = 1")
print(f"  {'gene':<10s} {'relev.':>6s} {'redund.':>7s} {'dir':>4s} {'opt':>3s} | "
      + " | ".join(f"{v.name + ' alone':>14s} {'effect':>7s}" for v in vals))
for i in np.argsort(-reln):
    print(f"  {cand[i]:<10s} {reln[i]:6.2f} {mean_red[i]:7.2f} {'up' if W[i, 0] > 0 else 'down':>4s} "
          f"{'*' if x1[i] else '':>3s} | "
          + " | ".join(f"{one[j][i]:14.2f} {delta[j][i]:+7.3f}" for j in range(len(vals))))
sel = x1.astype(bool)
print(f"  QUBO optimum vs the rest: mean relevance {reln[sel].mean():.2f} vs {reln[~sel].mean():.2f}; "
      f"mean redundancy {mean_red[sel].mean():.2f} vs {mean_red[~sel].mean():.2f}")
for j, v in enumerate(vals):
    print(f"  {v.name}: Spearman(relevance, alone) {spearmanr(reln, one[j])[0]:+.2f}; "
          f"Spearman(redundancy, alone) {spearmanr(mean_red, one[j])[0]:+.2f}; "
          f"Spearman(relevance, effect) {spearmanr(reln, delta[j])[0]:+.2f}; "
          f"Spearman(redundancy, effect) {spearmanr(mean_red, delta[j])[0]:+.2f}; "
          f"reversed direction {int((one[j] < 0.5).sum())}/{n}")
print(f"  Spearman(relevance, redundancy) = {spearmanr(reln, mean_red)[0]:+.2f}; agreement of effects "
      f"between cohorts = {spearmanr(delta[0], delta[1])[0]:+.2f}")

print("\n=== Redundancy-weight sweep on the saved landscape (alpha = 1, k = 8) ===")
print("  rho = Spearman(energy, external AUC) within panel size, median over sizes (negative is what an")
print("  informative objective should give); pct = share of all enumerated panels at or below the optimum's AUC")
print(f"  {'beta':>6s} {'size':>4s} | " + " | ".join(f"{v.name:>9s} {'pct':>4s} {'rho':>6s} {'low1%':>6s}" for v in vals)
      + " | optimum")
for beta, note in ((0.0, "relevance only"), (0.05, ""), (0.1, ""), (0.25, "= 2/k, classical mRMR balance"),
                   (0.5, ""), (1.0, "used so far"), (2.0, "")):
    q = build_mrmr_qubo(rel, red, k=K, alpha=1.0, beta=beta)
    e = np.concatenate([audit.qubo_energies(q, c) for c in combos])
    idx = np.where(audit.exact_qubo_minimum(q)[0] == 1)[0]
    cells = []
    low = np.argsort(e)[:max(1, len(e) // 100)]
    for (Zt, yt), a in zip(tests, aucs):
        ao = audit.auc(yt, audit.panel_scores(Ztr, ytr, Zt, idx, exact=True))
        rho = np.median([spearmanr(e[size == s], a[size == s])[0] for s in sizes])
        cells.append(f"{ao:9.3f} {100 * np.mean(a <= ao + 1e-9):4.0f} {rho:+6.2f} {a[low].mean():6.3f}")
    print(f"  {beta:6.2f} {len(idx):4d} | " + " | ".join(cells) + " | " + " ".join(cand[i] for i in idx)
          + (f"   <- {note}" if note else ""))
