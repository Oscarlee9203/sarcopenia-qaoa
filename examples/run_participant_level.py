"""
Audit 3 -- participant-level inference for a cohort with repeated biopsies.

GSE28422 sampled each participant several times; the 54 resting ("Pre") arrays
come from 28 people. A bootstrap or permutation test that treats the arrays as
54 independent individuals is too optimistic. This script repeats the fixed-
panel external validation with the participant as the unit:

  * cluster bootstrap CI   (participants resampled, all their arrays kept)
  * participant permutation p (labels shuffled between participants)
  * one score per participant (decision score averaged over that person's arrays)
  * one biopsy per participant (first visit; or a random biopsy, many draws)
  * each time point separately, and each sex separately

Step 1 -- look at the metadata and check that participants are recognised:
  python examples/run_participant_level.py \
     --disc "GSE1428|Older|Young" \
     --val  "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young" \
     --inspect

Step 2 -- run the analysis (add --subject-regex / --map-csv / --infer-pairs if
step 1 did not recognise the participants):
  python examples/run_participant_level.py \
     --disc "GSE1428|Older|Young" \
     --val  "GSE28422|Pre_Male_Old,Pre_Female_Old|Pre_Male_Young,Pre_Female_Young" \
     --panel HOXB2 FZD1 FZD2 WNT11 GADD45G NDN \
     --outdir audit_out/participant
"""

import argparse
import json
import os
import re
import warnings

import numpy as np

from sarcopenia_qaoa import audit

warnings.filterwarnings("ignore", category=FutureWarning)


def line(label, n, a, lo, hi, p=None, note=""):
    ptxt = "" if p is None else (f"  p = {p:.4f}" if p >= 0.0005 else "  p < 0.0005")
    print(f"  {label:<46s} n = {n:<3d} AUC {a:.3f}  95% CI [{lo:.3f}, {hi:.3f}]{ptxt}  {note}")
    return {"label": label, "n": int(n), "auc": float(a), "ci": [float(lo), float(hi)],
            "p": None if p is None else float(p)}


def sample_perm_p(y, s, n_perm, seed):
    rng = np.random.default_rng(seed)
    obs = audit.auc(y, s)
    ge = sum(audit.auc(rng.permutation(y), s) >= obs for _ in range(n_perm))
    return (1.0 + ge) / (n_perm + 1.0)


def main():
    ap = argparse.ArgumentParser(description="Participant-level external validation")
    ap.add_argument("--disc", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--panel", nargs="+", default=None)
    ap.add_argument("--inspect", action="store_true", help="print sample metadata and detection, then exit")
    ap.add_argument("--subject-regex", default=None, help="regex whose first group is the participant ID")
    ap.add_argument("--timepoint-regex", default=None, help="regex whose first group is the time point")
    ap.add_argument("--map-csv", default=None, help="CSV with header sample,participant[,timepoint]")
    ap.add_argument("--infer-pairs", action="store_true",
                    help="fallback: pair repeated biopsies by expression similarity")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--no-gene-map", action="store_true")
    ap.add_argument("--destdir", default="./geo_cache")
    ap.add_argument("--outdir", default="audit_out/participant")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gm = not args.no_gene_map

    print("Loading cohorts ...")
    val = audit.load_from_spec(args.val, args.destdir, gm)
    y = val.ds.y

    if args.inspect:
        print(f"\nMetadata of the {len(y)} labelled samples in {val.name}:")
        for sid, lab, m in zip(val.sample_ids, y, val.meta):
            print(f"  {sid}  label {lab}  {m}")
        print("\nParticipant detection:")
        ids, how = audit.resolve_participants(val, subject_regex=args.subject_regex,
                                              map_csv=args.map_csv, infer_pairs=args.infer_pairs)
        tps, pat = audit.parse_timepoints(val.meta, args.timepoint_regex)
        print(f"  participants: {how}" + (f" -> {len(np.unique(ids))} people" if ids is not None else ""))
        print(f"  time points : {'not recognised' if tps is None else ', '.join(sorted(set(map(str, tps))))}"
              + (f" (pattern {pat})" if pat else ""))
        if ids is None:
            print("\n  Participants were not recognised. Look at the lines above for the field that "
                  "identifies a person,\n  then pass --subject-regex '<pattern with one group>' "
                  "(for example '_(S\\d+)'), or --map-csv, or --infer-pairs.")
        return

    if not args.panel:
        ap.error("--panel is required (unless --inspect)")
    os.makedirs(args.outdir, exist_ok=True)
    disc = audit.load_from_spec(args.disc, args.destdir, gm)
    genes = [g for g in args.panel if g in set(disc.ds.gene_names) and g in set(val.ds.gene_names)]
    if len(genes) < len(args.panel):
        print(f"  WARNING: not in both cohorts and dropped: {[g for g in args.panel if g not in genes]}")
    Ztr = audit.zscore(audit.restrict(disc.ds, genes).X)
    Zte = audit.zscore(audit.restrict(val.ds, genes).X)
    score = audit.panel_scores(Ztr, disc.ds.y, Zte, list(range(len(genes))))
    print(f"  panel ({len(genes)}): {', '.join(genes)}")

    print("Identifying participants ...")
    ids, how = audit.resolve_participants(val, subject_regex=args.subject_regex,
                                          map_csv=args.map_csv, infer_pairs=args.infer_pairs)
    tps, pat = audit.parse_timepoints(val.meta, args.timepoint_regex)
    if args.map_csv:
        import csv
        rows = list(csv.DictReader(open(args.map_csv, newline="")))
        if rows and "timepoint" in rows[0]:
            look = {r["sample"].strip(): r["timepoint"].strip() for r in rows}
            tps = np.array([look[s] for s in val.sample_ids], dtype=str)

    out = {"cohort": val.name, "panel": genes, "participants_by": how, "results": []}
    print(f"\n=== {val.name}: fixed panel trained on {disc.name} ===")
    a, lo, hi = audit.sample_bootstrap_auc(y, score, args.n_boot, args.seed)
    out["results"].append(line("Arrays treated as independent (as reported)", len(y), a, lo, hi,
                               sample_perm_p(y, score, args.n_perm, args.seed)))

    if ids is None:
        print("\n  Participants could not be identified, so participant-level inference was not run.")
        print("  Run with --inspect to see the metadata, then use --subject-regex, --map-csv or --infer-pairs.")
    else:
        uniq, counts = np.unique(ids, return_counts=True)
        lab = np.array([y[ids == u][0] for u in uniq])
        out["design"] = {"n_participants": int(len(uniq)), "aged": int(lab.sum()), "young": int((lab == 0).sum()),
                         "arrays_per_participant": {int(c): int((counts == c).sum()) for c in np.unique(counts)}}
        print(f"  design: {len(uniq)} participants ({int(lab.sum())} aged, {int((lab == 0).sum())} young); "
              f"arrays per participant {out['design']['arrays_per_participant']}; identified by {how}")
        a, lo, hi = audit.cluster_bootstrap_auc(y, score, ids, args.n_boot, args.seed)
        p = audit.cluster_permutation_p(y, score, ids, args.n_perm, args.seed)
        out["results"].append(line("All arrays, participants resampled", len(uniq), a, lo, hi, p,
                                   "<- use this interval"))
        yp, sp, _ = audit.participant_mean(y, score, ids)
        a, lo, hi = audit.sample_bootstrap_auc(yp, sp, args.n_boot, args.seed)
        out["results"].append(line("One averaged score per participant", len(yp), a, lo, hi,
                                   sample_perm_p(yp, sp, args.n_perm, args.seed)))
        rng = np.random.default_rng(args.seed)
        one = []
        for _ in range(1000):
            perm = rng.permutation(len(y))
            _, first = np.unique(ids[perm], return_index=True)
            pick = perm[first]
            one.append(audit.auc(y[pick], score[pick]))
        one = np.array(one)
        out["results"].append(line("One random biopsy per participant (1,000 draws)", len(uniq),
                                   one.mean(), np.percentile(one, 2.5), np.percentile(one, 97.5),
                                   note="(interval = spread over draws)"))

    if tps is not None:
        print(f"  by time point (pattern {pat or 'mapping file'}):")
        for tp in sorted(set(tps)):
            m = tps == tp
            if len(np.unique(y[m])) < 2:
                continue
            dup = ids is not None and len(np.unique(ids[m])) < m.sum()
            if ids is not None and dup:
                a, lo, hi = audit.cluster_bootstrap_auc(y[m], score[m], ids[m], args.n_boot, args.seed)
            else:
                a, lo, hi = audit.sample_bootstrap_auc(y[m], score[m], args.n_boot, args.seed)
            out["results"].append(line(f"  time point {tp} only", int(m.sum()), a, lo, hi,
                                       sample_perm_p(y[m], score[m], args.n_perm, args.seed) if not dup else None,
                                       "(one array per participant)" if not dup else "(participants resampled)"))
    else:
        print("  time points were not recognised in the metadata (use --timepoint-regex to analyse them).")

    sex = np.array([("female" if re.search(r"female|women", m, re.I) else
                     "male" if re.search(r"(?<![a-z])male|(?<![a-z])men(?![a-z])", m, re.I) else "") for m in val.meta])
    if set(sex) >= {"male", "female"}:
        print("  by sex:")
        for sx in ("male", "female"):
            m = sex == sx
            if len(np.unique(y[m])) < 2:
                continue
            if ids is not None:
                a, lo, hi = audit.cluster_bootstrap_auc(y[m], score[m], ids[m], args.n_boot, args.seed)
                nn, note = len(np.unique(ids[m])), "(participants resampled)"
            else:
                a, lo, hi = audit.sample_bootstrap_auc(y[m], score[m], args.n_boot, args.seed)
                nn, note = int(m.sum()), "(arrays)"
            out["results"].append(line(f"  {sx}", nn, a, lo, hi, note=note))

    json.dump(out, open(os.path.join(args.outdir, "participant_level.json"), "w"), indent=1)
    print(f"\nOutput -> {os.path.join(args.outdir, 'participant_level.json')}")


if __name__ == "__main__":
    main()
