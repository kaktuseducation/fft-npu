#!/usr/bin/env python3
"""22_matrix_summary.py -- the whole-matrix repeat campaign, condensed.

The per-cell data are in campaign/matrix/matrix_repeat.csv; this script turns
them into the few numbers the thesis needs:

  * how much of the matrix was re-measured, and with how many runs;
  * the distribution of the per-cell coefficient of variation, with and
    without the cold first run of each process;
  * how the single draw recorded in the matrix compares with the range of
    its own repeats -- how often the one number the thesis quotes is an
    outlier of the repeats of the same cell;
  * how the uncertainty follows the host share of the cell;
  * which cells decide the two axis verdicts that change.

    python3 22_matrix_summary.py

Output: campaign/matrix/matrix_summary.txt (this text) and
        campaign/matrix/cell_stats.csv (one row per cell).
"""
import csv
import os
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CAMPDIR = os.path.join(ROOT, "campaign", "matrix")

KEY = ["impl", "variant", "radix", "butterfly", "scheme", "granularity",
       "layout", "unit", "terms", "mm", "N", "tile", "min_t", "cube_batch",
       "cores", "cpu_first"]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cv(vals):
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    if not m:
        return 0.0
    sd = statistics.stdev(vals)
    return 100.0 * sd / m


def pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def main():
    rows = load(os.path.join(CAMPDIR, "matrix_repeat.csv"))
    if not rows:
        print("[ERROR ] no campaign rows -- run 20_matrix_repeat.py first")
        return 1

    cells = defaultdict(lambda: {"total": [], "cpu": [], "npu": [],
                                 "runs": [], "cold": {}})
    for r in rows:
        try:
            t = float(r["total_us"])
        except (TypeError, ValueError, KeyError):
            continue
        proj = r.get("project", "")
        k = (proj,) + tuple((r.get(c) or "").strip() for c in KEY)
        c = cells[k]
        c["total"].append(t)
        try:
            c["cpu"].append(float(r.get("cpu_us") or 0.0))
        except ValueError:
            c["cpu"].append(0.0)
        try:
            c["npu"].append(float(r.get("npu_us") or 0.0))
        except ValueError:
            c["npu"].append(0.0)
        try:
            rn = int(r.get("run") or 0)
        except ValueError:
            rn = 0
        c["runs"].append(rn)
        if (r.get("cold") or "") == "1":
            c["cold"][rn] = t

    out = []
    stats_rows = []
    for k, c in cells.items():
        vals = c["total"]
        warm = vals[1:] if len(vals) > 1 else vals
        med = statistics.median(vals)
        med_warm = statistics.median(warm)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cv_all = cv(vals)
        cv_warm = cv(warm)
        host = 100.0 * statistics.mean(c["cpu"]) / statistics.mean(c["total"]) \
            if statistics.mean(c["total"]) else 0.0
        first = c["cold"].get(1)
        row = dict(zip(KEY, k[1:]))
        row.update({
            "project": k[0], "n_runs": len(vals),
            "median_us": "%.2f" % med, "mean_us": "%.2f" % statistics.mean(vals),
            "sd_us": "%.2f" % sd, "iqr_us": "%.2f" % (
                sorted(vals)[(3 * len(vals)) // 4] - sorted(vals)[len(vals) // 4]),
            "cv_percent": "%.1f" % cv_all, "cv_percent_warm": "%.1f" % cv_warm,
            "min_us": "%.2f" % min(vals), "max_us": "%.2f" % max(vals),
            "host_share_percent": "%.0f" % host,
            "first_run_us": "%.2f" % first if first else "",
            "first_over_median": "%.3f" % (first / med) if first else "",
        })
        stats_rows.append(row)
        out.append({"proj": k[0], "n": len(vals), "cv": cv_all, "cv_warm": cv_warm,
                    "med": med, "host": host, "first": first,
                    "min": min(vals), "max": max(vals), "row": row})

    with open(os.path.join(CAMPDIR, "cell_stats.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(stats_rows, key=lambda r: (r["project"], r["N"],
                                                       r["variant"])))

    lines = []
    add = lines.append
    add("=" * 78)
    add("WHOLE-MATRIX REPEAT CAMPAIGN -- SUMMARY")
    add("=" * 78)

    by_proj = defaultdict(list)
    for o in out:
        by_proj[o["proj"]].append(o)

    add("")
    add("1. coverage")
    total_runs = sum(o["n"] for o in out)
    add("   cells measured            : %d" % len(out))
    add("   timed runs recorded       : %d" % total_runs)
    for proj in sorted(by_proj):
        add("   %-10s cells : %d" % (proj, len(by_proj[proj])))

    add("")
    add("2. per-cell uncertainty (all runs / with the cold first run removed)")
    add("   %-10s %-22s %-22s" % ("project", "cv median/p90/max", "warm median/p90/max"))
    for proj in sorted(by_proj):
        o = by_proj[proj]
        a = [x["cv"] for x in o]
        wv = [x["cv_warm"] for x in o]
        add("   %-10s %6.1f /%6.1f /%6.1f      %6.1f /%6.1f /%6.1f"
            % (proj, statistics.median(a), pct(a, 90), max(a),
               statistics.median(wv), pct(wv, 90), max(wv)))
        add("   %-10s cells with cv > 20%%: %d (%.0f%%); warm: %d (%.0f%%)"
            % (proj, sum(1 for v in a if v > 20),
               100.0 * sum(1 for v in a if v > 20) / len(a),
               sum(1 for v in wv if v > 20),
               100.0 * sum(1 for v in wv if v > 20) / len(wv)))

    add("")
    add("3. the cold first run")
    cold = [o for o in out if o["first"]]
    ratios = [o["first"] / o["med"] for o in cold if o["med"]]
    add("   cells with a marked cold run : %d" % len(cold))
    if ratios:
        add("   first / median: median %.3f, p90 %.3f, max %.3f"
            % (statistics.median(ratios), pct(ratios, 90), max(ratios)))
        add("   cells where the cold run alone pushes cv over 20%%: %d"
            % sum(1 for o in out if o["cv"] > 20 and o["cv_warm"] <= 20))
        add("   cells where the first run is more than 20%% slower: %d (%.0f%%)"
            % (sum(1 for r in ratios if r > 1.2),
               100.0 * sum(1 for r in ratios if r > 1.2) / len(ratios)))

    add("")
    add("4. the single draw recorded in the matrix against the repeats of the")
    add("   same cell: how far is the quoted number from the median, and how")
    add("   often does it fall outside the range of its own repeats")
    matrix = {}
    for proj in ("OddFFT", "FFTBench"):
        for r in load(os.path.join(ROOT, proj, "output", "matrix_final.csv")):
            if (r.get("status") or "").strip().upper() != "PASS":
                continue
            try:
                v = float(r["total_us"])
            except (KeyError, TypeError, ValueError):
                continue
            k = (proj,) + tuple((r.get(c) or "").strip() for c in KEY)
            matrix[k] = v
    devs, outside_low, outside_high, missing = [], 0, 0, 0
    for o in out:
        k = (o["proj"],) + tuple((o["row"][c] or "").strip() for c in KEY)
        if k not in matrix:
            missing += 1
            continue
        mv = matrix[k]
        if o["med"]:
            devs.append(abs(mv - o["med"]) / o["med"] * 100.0)
        if mv < o["min"]:
            outside_low += 1
        elif mv > o["max"]:
            outside_high += 1
    n_cmp = len(devs)
    if devs:
        add("   cells compared with the matrix value : %d (no matrix match: %d)"
            % (n_cmp, missing))
        add("   |matrix value - median| / median: median %.1f%%, p90 %.1f%%, max %.1f%%"
            % (statistics.median(devs), pct(devs, 90), max(devs)))
        add("   matrix value outside the range of its own repeats: %d (%.1f%%)"
            % (outside_low + outside_high,
               100.0 * (outside_low + outside_high) / max(1, n_cmp)))
        add("       below the slowest repeat : %d" % outside_low)
        add("       above the fastest repeat : %d" % outside_high)
    cold_dev = []
    for o in out:
        if o["first"] and o["med"]:
            cold_dev.append(abs(o["first"] - o["med"]) / o["med"] * 100.0)
    if cold_dev:
        add("   |first run - median| / median: median %.1f%%, p90 %.1f%%, max %.1f%%"
            % (statistics.median(cold_dev), pct(cold_dev, 90), max(cold_dev)))

    add("")
    add("5. uncertainty against the host share of the cell")
    buckets = [(0, 10), (10, 50), (50, 90), (90, 101)]
    add("   %-16s %-8s %-10s %-10s" % ("host share", "cells", "cv median", "cv p90"))
    for lo, hi in buckets:
        sel = [o["cv"] for o in out if lo <= o["host"] < hi]
        if sel:
            add("   %-16s %-8d %-10.1f %-10.1f"
                % ("%d-%d%%" % (lo, hi - 1 if hi < 101 else 100), len(sel),
                   statistics.median(sel), pct(sel, 90)))

    add("")
    add("6. the cells with the largest deviation of their first run")
    add("   %-9s %-8s %-26s %-9s %-9s %-8s" %
        ("project", "N", "variant", "median", "first", "ratio"))
    for o in sorted([x for x in out if x["first"]],
                    key=lambda x: -(x["first"] / x["med"] if x["med"] else 0))[:15]:
        add("   %-9s %-8s %-26s %-9.2f %-9.2f %-8.3f"
            % (o["proj"], o["row"]["N"], (o["row"]["impl"] + "/" +
                                         o["row"]["variant"])[:26],
               o["med"], o["first"], o["first"] / o["med"] if o["med"] else 0))

    txt = "\n".join(lines) + "\n"
    path = os.path.join(CAMPDIR, "matrix_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print("written: %s" % path)
    print("written: %s" % os.path.join(CAMPDIR, "cell_stats.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
