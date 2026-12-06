"""Post hoc sensitivity analysis of the Part B synthesis: the two validation series for bone mineral density (GSE56814,
GSE56815) come from one group and their records do not say whether participants are shared. The synthesis is repeated
with either series omitted and with the task omitted. Reads prereg_out/partB_RESULT.json; nothing is re-estimated from
expression data. The bootstrap draws of single cohorts were not stored, so the standard error of a single cohort is
taken as the width of its 95% bootstrap interval divided by 3.92; the first lines show how close that is for the
task-level differences, where the bootstrap standard error is stored.   python examples/bmd_sensitivity_synthesis.py"""
import json, os
import numpy as np

SE_FLOOR, TASK, SERIES = 0.005, "bone mineral density", ("GSE56814", "GSE56815")
B = json.load(open(os.path.join(os.environ.get("OUT_DIR", "prereg_out"), "partB_RESULT.json"))); S = B["synthesis"]


def pooled(est, se):                                    # DerSimonian-Laird, as in run_partB.py
    est, se = np.asarray(est, float), np.maximum(np.asarray(se, float), SE_FLOOR)
    w = 1.0 / se ** 2; m = (w * est).sum() / w.sum(); q = (w * (est - m) ** 2).sum(); c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (len(est) - 1)) / c) if c > 0 else 0.0
    ws = 1.0 / (se ** 2 + tau2); mr = (ws * est).sum() / ws.sum(); sr = 1.0 / np.sqrt(ws.sum())
    return float(mr), float(mr - 1.96 * sr), float(mr + 1.96 * sr)


width_se = lambda r: (r["ci"][1] - r["ci"][0]) / 3.92
C = B["tasks"][TASK]["arms"]["normalised"]["cohorts"]
for key, name, path in (("opt", "QUBO optimum minus relevance only", lambda c: c["optimum_minus_relevance"]),
                        ("rq", "RQAOA mean minus relevance only", lambda c: c["rqaoa"]["mean_minus_relevance_only"])):
    pt = S[key]["per_task"]; tasks = list(pt)
    ratio = [pt[t]["se"] / width_se(pt[t]) for t in tasks]
    print(f"\n### {name}\n  bootstrap standard error / (interval width / 3.92), eight task-level differences: {min(ratio):.2f} to {max(ratio):.2f}")
    for tag, stored in (("all tasks", "all tasks"), ("without tasks near the ceiling", "without tasks near the ceiling")):
        sel = [t for t in tasks if tag == "all tasks" or t not in S["ceiling_tasks"]]
        m, lo, hi = pooled([pt[t]["diff"] for t in sel], [pt[t]["se"] for t in sel]); ref = S[key][stored]
        ok = abs(m - ref["random_effects"]) < 1e-9 and abs(lo - ref["ci"][0]) < 1e-9 and abs(hi - ref["ci"][1]) < 1e-9
        print(f"  {tag} ({len(sel)}): as run {m:+.4f} [{lo:+.4f}, {hi:+.4f}]   stored result reproduced: {'yes' if ok else 'NO'}")
        for g in SERIES:
            r = path(C[g]); est = [r["diff"] if t == TASK else pt[t]["diff"] for t in sel]; se = [width_se(r) if t == TASK else pt[t]["se"] for t in sel]
            m, lo, hi = pooled(est, se)
            print(f"      {TASK} from {g} alone ({r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]): {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; unweighted mean {np.mean(est):+.4f}")
        rest = [t for t in sel if t != TASK]; m, lo, hi = pooled([pt[t]["diff"] for t in rest], [pt[t]["se"] for t in rest])
        print(f"      {TASK} omitted ({len(rest)} tasks): {m:+.4f} [{lo:+.4f}, {hi:+.4f}]; unweighted mean {np.mean([pt[t]['diff'] for t in rest]):+.4f}")
