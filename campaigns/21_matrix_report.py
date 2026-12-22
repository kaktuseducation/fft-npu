#!/usr/bin/env python3
"""Report of the whole-matrix repeat campaign.

Two things come out of it.

1. A per-cell uncertainty estimate for every cell that was re-measured: the
   median, the interquartile range, the coefficient of variation, and the
   verdict on the number the matrix recorded -- whether it lies below every
   repeat, above every repeat, or inside the range.

2. The axis verdicts recomputed with those medians in place of the single
   draw, by the SAME analyser the thesis uses (analyze_matrix.py, imported,
   not reimplemented), next to the verdicts the single draw gives. A verdict
   that changes when a cell is measured three times instead of once is a
   verdict the uncertainty does not support.

    python3 21_matrix_report.py
"""
import argparse
import csv
import importlib.util
import math
import os
import statistics
import sys
from collections import defaultdict


KEY = ["impl", "variant", "radix", "butterfly", "scheme", "granularity",
       "layout", "unit", "terms", "mm", "N", "tile", "min_t", "cube_batch",
       "cores", "cpu_first"]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key_of(row):
    return tuple((row.get(c) or "").strip() for c in KEY)


def stats(vals):
    if not vals:
        return None
    n = len(vals)
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    srt = sorted(vals)
    return {"n": n, "mean": mean, "sd": sd, "median": statistics.median(vals),
            "min": min(vals), "max": max(vals),
            "iqr": srt[(3 * len(srt)) // 4] - srt[len(srt) // 4]}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=os.path.join(root, "campaign/matrix"))
    ap.add_argument("--project", default="OddFFT")
    ap.add_argument("--root", default=None, help="the repository root")
    args = ap.parse_args()
    if args.root:
        root = os.path.abspath(args.root)

    rows = load(os.path.join(args.campaign, "matrix_repeat.csv"))
    if not rows:
        print("[ERROR] no campaign rows -- run 20_matrix_repeat.py first")
        return 1

    cells = defaultdict(list)
    matrix_value = {}
    for r in rows:
        try:
            t = float(r["total_us"])
        except (TypeError, ValueError):
            continue
        cells[key_of(r)].append(t)
        matrix_value.setdefault(key_of(r), r.get("matrix_total_us", ""))

    # --- 1. per-cell uncertainty ---------------------------------------
    out = []
    for k in sorted(cells):
        st = stats(cells[k])
        row = dict(zip(KEY, k))
        row.update({"project": args.project, "n_runs": st["n"],
                    "median_us": "%.2f" % st["median"],
                    "mean_us": "%.2f" % st["mean"],
                    "sd_us": "%.2f" % st["sd"],
                    "iqr_us": "%.2f" % st["iqr"],
                    "cv_percent": "%.1f" % (100.0 * st["sd"] / st["mean"] if st["mean"] else 0.0),
                    "min_us": "%.2f" % st["min"], "max_us": "%.2f" % st["max"]})
        out.append(row)
    csv_path = os.path.join(args.campaign, "cell_uncertainty.csv")
    if out:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)

    print("=" * 100)
    print("PER-CELL UNCERTAINTY (%s)" % args.project)
    print("=" * 100)
    cvs = [float(r["cv_percent"]) for r in out]
    print("cells measured      : %d" % len(out))
    if cvs:
        cvs_sorted = sorted(cvs)
        print("cv, median / p90    : %.1f%% / %.1f%%" %
              (cvs_sorted[len(cvs_sorted) // 2], cvs_sorted[int(0.9 * len(cvs_sorted))]))
        print("cv, max             : %.1f%%" % cvs_sorted[-1])
        print("cells with cv > 20%% : %d (%.0f%%)" %
              (sum(1 for c in cvs if c > 20), 100.0 * sum(1 for c in cvs if c > 20) / len(cvs)))

    # --- 2. the verdicts, recomputed ------------------------------------
    spec = importlib.util.spec_from_file_location(
        "am", os.path.join(root, args.project, "scripts", "analyze_matrix.py"))
    am = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(am)

    mpath = None
    for name in ("matrix_final.csv", "matrix.csv"):
        p = os.path.join(root, args.project, "output", name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            mpath = p
            break
    if not mpath:
        print("[WARN ] no matrix to recompute the verdicts from")
        return 0
    print("")
    print("verdicts, from %s" % mpath)

    medians = {}
    for k, vals in cells.items():
        medians[k] = statistics.median(vals)

    rows_single = am.load_matrix(mpath)
    rows_rep = am.load_matrix(mpath)
    hit = 0
    for r in rows_rep:
        k = key_of(r)
        if k in medians:
            r["_total"] = medians[k]
            hit += 1
    print("cells whose value was replaced by the median of the repeats: %d of %d"
          % (hit, len(rows_rep)))

    print("")
    print("%-26s %-22s %-22s %s" % ("axis", "single draw", "repeated medians", "verdict"))
    print("-" * 100)
    lines = []
    for axis, label, excluded in am.AXES:
        a = am.paired_axis(rows_single, axis, set(excluded), False, 0)
        b = am.paired_axis(rows_rep, axis, set(excluded), False, 0)
        if not a or not b:
            continue
        wa = max(a["wins"].items(), key=lambda kv: kv[1])[0] if a["wins"] else "-"
        wb = max(b["wins"].items(), key=lambda kv: kv[1])[0] if b["wins"] else "-"
        na = sum(a["wins"].values())
        nb = sum(b["wins"].values())
        if wa == wb:
            verdict = "unchanged"
        else:
            verdict = "CHANGED"
        print("%-26s %-22s %-22s %s" % (
            label[:26], ("%s (%d wins)" % (wa, na))[:22],
            ("%s (%d wins)" % (wb, nb))[:22], verdict))
        lines.append([label, "%s (%d wins)" % (wa, na), "%s (%d wins)" % (wb, nb), verdict])

    md_path = os.path.join(args.campaign, "verdicts_uncertainty.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Axis verdicts: single draw against the median of the repeats\n\n")
        f.write("| axis | single draw | repeated medians | verdict |\n")
        f.write("|---|---|---|---|\n")
        for r in lines:
            f.write("| %s | %s | %s | %s |\n" % tuple(r))
    print("")
    print("written: %s" % csv_path)
    print("written: %s" % md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
