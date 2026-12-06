"""Survey of sample-level offsets between classes in curated GEO DataSets (GDS). Descriptive; rules fixed before the run.

Census of GDS1 ... GDS7000. A data set is eligible if
  - its samples are human, it has one channel and its value type is 'count' or 'transformed count';
  - it has a curated subset of type 'disease state' with a control level (description matching CONTROL_RX) and at
    least one other level, or, failing that, a subset of type 'age' with at least two levels;
  - both groups have at least MIN_N samples. Groups: control against the largest other level (disease state),
    or the two largest levels (age).
For each eligible data set, on the values as deposited:
  share_raw   percentage of features whose mean is lower in group B than in group A (deposited scale)
  share_log2  the same after log2 when the 99th percentile exceeds 50 (the rule of the audited pipeline)
  share_qn    the same after per-sample quantile normalisation of the log2 values
  auc_median  AUC of the sample median (log2 scale) for B against A
A data set is 'flagged' when a share lies outside 35-65%. No expression-based selection of data sets is made.

  python examples/survey_gds_offsets.py            census (resumable; results in prereg_out/gds_offset_survey.jsonl)
  PROBE=GDS287 python examples/survey_gds_offsets.py   print the parsed header of one data set and stop
"""
import gzip, io, json, os, re, sys, time, urllib.request
import numpy as np

MIN_N, BAND, LAST_ID = 8, (35.0, 65.0), 7000
CONTROL_RX = re.compile(r"\b(control|controls|normal|healthy|non-?diseased|unaffected)\b", re.I)
OUT = os.environ.get("OUT_DIR", "prereg_out"); LOCAL = os.environ.get("GDS_LOCAL_DIR")
JSONL = os.path.join(OUT, "gds_offset_survey.jsonl")


def url(i):
    stub = "GDSnnn" if i < 1000 else f"GDS{i // 1000}nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/datasets/{stub}/GDS{i}/soft/GDS{i}.soft.gz"


def open_gds(i):
    if LOCAL:
        p = os.path.join(LOCAL, f"GDS{i}.soft.gz")
        return gzip.open(p, "rt", errors="replace") if os.path.exists(p) else None
    for attempt in range(3):
        try:
            r = urllib.request.urlopen(url(i), timeout=120)
            return io.TextIOWrapper(gzip.GzipFile(fileobj=r), errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return "error"


def header(fh):
    """Dataset fields and curated subsets, read up to the start of the value table."""
    d, subsets, cur = {}, [], None
    for ln in fh:
        ln = ln.rstrip("\n")
        if ln.lower().startswith("!dataset_table_begin"):
            break
        if ln.startswith("^"):
            cur = {} if ln.upper().startswith("^SUBSET") else None
            if cur is not None:
                subsets.append(cur)
            continue
        if ln.startswith("!") and "=" in ln:
            k, v = ln[1:].split("=", 1); k, v = k.strip().lower(), v.strip()
            if cur is not None and k.startswith("subset_"):
                cur[k[7:]] = v
            elif k.startswith("dataset_"):
                d.setdefault(k[8:], v)
    return d, subsets


def choose(d, subsets):
    """Two groups (name, GSM list) and the subset type, or a reason for ineligibility."""
    if "homo sapiens" not in d.get("sample_organism", "").lower():
        return None, "not human"
    if d.get("value_type", "").lower() not in ("count", "transformed count"):
        return None, "value type " + d.get("value_type", "?")
    if d.get("channel_count", "1").strip() not in ("1", ""):
        return None, "channels"
    by = {}
    for s in subsets:
        ids = [x.strip() for x in s.get("sample_id", "").split(",") if x.strip()]
        by.setdefault(s.get("type", "").lower(), []).append((s.get("description", ""), ids))
    lv = by.get("disease state", [])
    ctrl = [x for x in lv if CONTROL_RX.search(x[0])]; other = [x for x in lv if not CONTROL_RX.search(x[0])]
    if ctrl and other:
        a = max(ctrl, key=lambda x: len(x[1])); b = max(other, key=lambda x: len(x[1])); kind = "disease state"
    elif len(by.get("age", [])) >= 2:
        a, b = sorted(by["age"], key=lambda x: -len(x[1]))[:2]; kind = "age"
    else:
        return None, "no eligible subset"
    if min(len(a[1]), len(b[1])) < MIN_N:
        return None, "group below %d" % MIN_N
    return (kind, a, b), ""


def table(fh, cols_needed):
    head = fh.readline().rstrip("\n").split("\t")
    pos = [head.index(c) for c in cols_needed if c in head]
    if len(pos) != len(cols_needed):
        return None
    rows = []
    for ln in fh:
        if ln.startswith("!dataset_table_end"):
            break
        p = ln.rstrip("\n").split("\t")
        try:
            rows.append([float(p[j]) if p[j] not in ("null", "", "NA") else np.nan for j in pos])
        except (ValueError, IndexError):
            continue
    return np.array(rows, float)


def auc(a, b):
    """AUC of b against a (Mann-Whitney), ties counted half."""
    x = np.concatenate([a, b]); r = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def qnorm(X):
    o = np.argsort(X, axis=0); ref = np.sort(X, axis=0).mean(1); Q = np.empty_like(X)
    for j in range(X.shape[1]):
        Q[o[:, j], j] = ref
    return Q


def analyse(X, na):
    """X: features x samples, the first na columns are group A."""
    X = X[np.isfinite(X).all(1)]
    if len(X) < 1000:
        return None
    share = lambda M: float(100 * np.mean(M[:, na:].mean(1) < M[:, :na].mean(1)))
    lin = bool(np.percentile(X, 99) > 50); L = np.log2(np.clip(X, 1.0, None)) if lin else X
    med = np.median(L, axis=0)
    return {"features": int(len(X)), "linear_scale": lin, "share_raw": share(X), "share_log2": share(L), "share_qn": share(qnorm(L)),
            "auc_median": auc(med[:na], med[na:])}


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("PROBE"):
        i = int(re.sub(r"\D", "", os.environ["PROBE"])); fh = open_gds(i)
        if fh in (None, "error"):
            sys.exit(f"GDS{i}: {fh}")
        d, subsets = header(fh); print(json.dumps(d, indent=1)[:1500]); print(json.dumps(subsets, indent=1)[:2500]); print(choose(d, subsets)); return
    done = {}
    if os.path.exists(JSONL):
        for ln in open(JSONL):
            r = json.loads(ln); done[r["id"]] = r
    t0, out = time.time(), open(JSONL, "a")
    for i in range(1, LAST_ID + 1):
        if i in done:
            continue
        rec = {"id": i}
        fh = open_gds(i)
        if fh is None:
            rec["status"] = "absent"
        elif fh == "error":
            rec["status"] = "download error"
        else:
            try:
                d, subsets = header(fh); sel, why = choose(d, subsets)
                rec.update(series=d.get("reference_series"), platform=d.get("platform"), value_type=d.get("value_type"), organism=d.get("sample_organism"),
                           samples=d.get("sample_count"), updated=d.get("update_date"), title=d.get("title", "")[:120])
                if sel is None:
                    rec["status"] = "ineligible: " + why
                else:
                    kind, a, b = sel; X = table(fh, a[1] + b[1])
                    res = analyse(X, len(a[1])) if X is not None and len(X) else None
                    if res is None:
                        rec["status"] = "ineligible: table"
                    else:
                        rec.update(status="eligible", subset=kind, group_a=a[0], n_a=len(a[1]), group_b=b[0], n_b=len(b[1]), **res)
            except Exception as exc:
                rec["status"] = f"error: {type(exc).__name__}: {str(exc)[:80]}"
            try:
                fh.close()
            except Exception:
                pass
        out.write(json.dumps(rec) + "\n"); out.flush(); done[i] = rec
        if i % 250 == 0:
            el = sum(r["status"] == "eligible" for r in done.values())
            print(f"  up to GDS{i}: {sum(r['status'] != 'absent' for r in done.values())} data sets read, {el} eligible, {(time.time() - t0) / 60:.0f} min", flush=True)
    summarise(list(done.values()))


def summarise(recs):
    E = [r for r in recs if r["status"] == "eligible"]
    from collections import Counter
    print("\n=== GDS offset survey")
    print("data sets read:", sum(r["status"] != "absent" for r in recs), "| eligible:", len(E), "| errors:", sum("error" in r["status"] for r in recs))
    print("ineligible, by reason:", dict(Counter(r["status"] for r in recs if r["status"].startswith("ineligible")).most_common(8)))
    out_band = lambda v, lo, hi: not (lo <= v <= hi)
    for name, S in (("all eligible", E), ("disease state", [r for r in E if r["subset"] == "disease state"]), ("age", [r for r in E if r["subset"] == "age"])):
        if not S:
            continue
        n = len(S); line = f"  {name:<14s} n {n:4d}"
        for k in ("share_raw", "share_log2", "share_qn"):
            v = np.array([r[k] for r in S])
            line += f" | {k}: outside 35-65 {100 * np.mean([out_band(x, *BAND) for x in v]):.1f}%, outside 20-80 {100 * np.mean([out_band(x, 20, 80) for x in v]):.1f}%, outside 10-90 {100 * np.mean([out_band(x, 10, 90) for x in v]):.1f}%"
        a = np.array([r["auc_median"] for r in S]); line += f" | sample-median AUC at most 0.2 or at least 0.8: {100 * np.mean(np.abs(a - 0.5) >= 0.3):.1f}%"
        print(line)
        v = np.array([r["share_log2"] for r in S]); print(f"      share_log2 quantiles (5, 25, 50, 75, 95): {np.round(np.percentile(v, [5, 25, 50, 75, 95]), 1).tolist()};  median |share - 50|: {np.median(np.abs(v - 50)):.1f}")
        fl = [r for r in S if out_band(r["share_log2"], *BAND)]
        if fl:
            print(f"      of {len(fl)} flagged on the log2 scale, still flagged after quantile normalisation: {sum(out_band(r['share_qn'], *BAND) for r in fl)}")
    idx = [r for r in E if r.get("series") == "GSE1428"]
    print("index case (reference series GSE1428):", [(f"GDS{r['id']}", round(r["share_raw"], 1), round(r["share_log2"], 1), round(r["share_qn"], 1), round(r["auc_median"], 2)) for r in idx] or "not among the eligible data sets")
    json.dump(E, open(os.path.join(OUT, "gds_offset_survey_eligible.json"), "w"), indent=0)
    print("written:", JSONL, "and gds_offset_survey_eligible.json")


if __name__ == "__main__":
    main()
