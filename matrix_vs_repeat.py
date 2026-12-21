#!/usr/bin/env python3
"""Compare the canonical matrix draw with the repeat campaign, cell by cell.

The canonical matrix records one draw per cell (or, for a few cells, a
handful of draws). The repeat campaign records thirty timed runs per cell.
This script joins the two on the cell key and reports whether the number
quoted in the dissertation is the value a reader would get again.

Cell key: <impl>/<variant>, N, tile, min_t. In the campaign the first part
is written as one string; in the matrix it is split across the columns
impl and variant, which is why a naive join on variant finds nothing.

Usage:
    python3 matrix_vs_repeat.py --campaign ./OddFFT/campaign/repeat_campaign.csv --matrix ./OddFFT/output/matrix_final.csv --export ./OddFFT/campaign/matrix_vs_repeat.csv
"""
import argparse
import csv
import os
import statistics
import sys


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def split_paths(spec):
    if not spec:
        return []
    return [p.strip() for p in spec.split(",") if p.strip()]


def load_campaign(paths):
    rows = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t = fnum(r.get("total_us"))
                if t is None:
                    continue
                r["_t"] = t
                r["_proc"] = int(r.get("process") or 0)
                r["_run"] = int(r.get("run") or 0)
                rows.append(r)
    return rows


def load_matrix(paths):
    """{(impl/variant, N, tile, min_t): [total_us, ...]} from the matrix tables."""
    out = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") != "PASS":
                    continue
                impl = (r.get("impl") or "").strip()
                var = (r.get("variant") or "").strip()
                names = [var]
                if impl:
                    names.insert(0, impl + "/" + var)
                mint = r.get("min_t")
                if mint is None or mint == "":
                    mint = "0"
                t = fnum(r.get("total_us"))
                if t is None:
                    continue
                for nm in names:
                    key = (nm, r.get("N"), r.get("tile"), mint)
                    out.setdefault(key, []).append(t)
                    if mint != "":
                        out.setdefault((nm, r.get("N"), r.get("tile"), ""), []).append(t)
    return out


def cell_key(r):
    """The cell, including the host binding mode.

    The matrix has no binding dimension: it was recorded in one host
    configuration, while the campaign measures both OMP binding modes. The
    statistics therefore have to be kept per mode, and the matrix value is
    reported against both of them."""
    return (r.get("project"), r.get("variant"), r.get("N"), r.get("tile"),
            r.get("min_t"), r.get("binding"))


def matrix_key(key):
    """The matrix has no binding dimension, so the mode is dropped."""
    return (key[1], key[2], key[3], key[4])


def load_reference(paths):
    """{(project, variant, N): [(quoted_us, source), ...]} from the thesis tables."""
    out = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                q = fnum(r.get("quoted_us"))
                if q is None:
                    continue
                key = (r.get("project"), r.get("variant"), r.get("N"))
                out.setdefault(key, []).append((q, r.get("source", "")))
    return out


def compare_to_quoted(q, mean, sd, vals):
    if q < min(vals):
        return "quoted below every repeat"
    if q > max(vals):
        return "quoted above every repeat"
    if sd > 0 and abs(q - mean) <= sd:
        return "quoted agrees within 1 sd"
    return "quoted differs from the repeat median"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", default="./OddFFT/campaign/repeat_campaign.csv",
                   help="campaign CSV, comma separated")
    p.add_argument("--matrix", default="./OddFFT/output/matrix_final.csv",
                   help="canonical matrix CSV, comma separated")
    p.add_argument("--reference", default=None,
                   help="thesis values to compare against: project,variant,N,quoted_us,source")
    p.add_argument("--export", default=None)
    args = p.parse_args()

    campaigns = split_paths(args.campaign)
    matrices = split_paths(args.matrix)
    refs = load_reference(split_paths(args.reference)) if args.reference else {}
    rows = load_campaign(campaigns)
    mat = load_matrix(matrices)
    if not rows:
        print("[ERROR] no usable campaign rows in " + ", ".join(campaigns))
        return 1

    cells = {}
    for r in rows:
        cells.setdefault(cell_key(r), []).append(r)

    print("=" * 118)
    print("MATRIX vs REPEATS")
    print("campaign: %s   (%d timed runs in %d cells)" %
          (", ".join(campaigns), len(rows), len(cells)))
    print("matrix:   " + (", ".join(matrices) or "(none found)"))
    print("=" * 118)
    print("%-46s %9s %5s %11s %8s %7s %11s %9s %6s  %-28s %10s  %s" %
          ("cell (project variant / tile / minT / binding)", "N", "tile",
           "repeat med", "repeat sd", "cv%", "matrix med",
           "diff %", "mx n", "verdict vs matrix", "quoted", "verdict vs quoted"))

    export = []
    unmatched = []
    for key in sorted(cells, key=lambda k: (k[0], k[1], int(k[2] or 0), k[3], k[4], k[5])):
        rs = cells[key]
        vals = [r["_t"] for r in rs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cv = 100.0 * sd / mean if mean else 0.0
        med = statistics.median(vals)
        mv = mat.get(matrix_key(key))
        if mv:
            mmed = statistics.median(mv)
            diff = 100.0 * (mmed - mean) / mean if mean else 0.0
            if mmed < min(vals):
                verdict = "MATRIX BELOW EVERY REPEAT"
            elif mmed > max(vals):
                verdict = "MATRIX ABOVE EVERY REPEAT"
            elif sd > 0 and abs(mmed - mean) <= sd:
                verdict = "agrees within 1 sd"
            else:
                verdict = "differs from the repeat median"
            mn = len(mv)
            mtxt = "%.2f" % mmed
        else:
            mmed = None
            diff = None
            mn = 0
            mtxt = "-"
            verdict = "no matrix row for this cell"
            unmatched.append(key)
        label = "%s %s t%s m%s %s" % (key[0], key[1], key[3], key[4], key[5])
        qs = refs.get((key[0], key[1], key[2]), [])
        if qs:
            qtxt = ",".join("%.2f" % q for q, _ in qs)
            qverdicts = " | ".join(compare_to_quoted(q, mean, sd, vals) for q, _ in qs)
        else:
            qtxt = "-"
            qverdicts = "no thesis value for this cell"
        print("%-46s %9s %5s %11.2f %8.2f %6.1f%% %11s %9s %6s  %-28s %10s  %s" %
              (label[:46], key[2], key[3], med, sd, cv, mtxt,
               ("%.1f" % diff) if diff is not None else "-", mn, verdict[:28],
               qtxt, qverdicts))
        export.append({
            "project": key[0],
            "variant": key[1], "N": key[2], "tile": key[3], "min_t": key[4],
            "binding": key[5],
            "n_runs": len(vals), "repeat_mean_us": round(mean, 2),
            "repeat_median_us": round(med, 2), "repeat_sd_us": round(sd, 2),
            "repeat_cv_percent": round(cv, 2),
            "repeat_min_us": round(min(vals), 2), "repeat_max_us": round(max(vals), 2),
            "matrix_median_us": ("%.2f" % mmed) if mmed is not None else "",
            "matrix_n": mn,
            "matrix_minus_repeat_percent": ("%.1f" % diff) if diff is not None else "",
            "verdict": verdict,
            "thesis_quoted_us": ";".join("%.2f" % q for q, _ in qs),
            "thesis_source": " | ".join(s for _, s in qs),
            "verdict_vs_thesis": qverdicts,
        })

    if unmatched:
        print("-" * 118)
        print("cells with no matrix row (%d):" % len(unmatched))
        for k in unmatched:
            print("    %s" % (k,))

    if args.export and export:
        with open(args.export, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(export[0].keys()))
            w.writeheader()
            for row in export:
                w.writerow(row)
        print("written: " + args.export)
    return 0


if __name__ == "__main__":
    sys.exit(main())
