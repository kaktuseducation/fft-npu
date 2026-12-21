#!/usr/bin/python3
# coding=utf-8
#
# repeat_summary.py — the campaign's numbers, and what they say about the
# verdicts the dissertation rests on.
#
# Usage:
#   python3 repeat_summary.py                     # auto-discovers the campaign
#   python3 repeat_summary.py --campaign a.csv,b.csv
#   python3 repeat_summary.py --matrix x.csv,y.csv
#   python3 repeat_summary.py --export ./output/repeat_summary.csv
#
# It answers three questions:
#
#   1. How uncertain is one cell?  mean, sd, cv, median, IQR, and the
#      decomposition into the spread WITHIN a process and the spread BETWEEN
#      processes — because those two have different causes and different
#      remedies.
#
#   2. Does the value the matrix recorded agree with the repeated
#      measurement?  The matrix records one draw; if that draw lies below
#      every repeat, it is a lucky sample and the number quoted from it is
#      biased upward. This is the check the dissertation describes, and this
#      script performs it for every cell of the campaign.
#
#   3. Is each verdict stable?  For the pairs the conclusions rest on, the
#      two cells are compared on every matched pair of runs, which is a
#      sign test on the repeated data rather than on one draw. The p-value
#      is the two-sided binomial probability of that count under H0.
#
# Dependencies: the standard library only.

import argparse
import csv
import math
import os
import statistics
import sys

# The pairs the conclusions rest on.
# (project, axis, [(label, variant, N, tile, min_t), ...])
PAIR_GROUPS = [
    ("OddFFT", "tile width",
     [("tile 352", "mix/frank_hi_psm_xs", "100800", "352", "8"),
      ("tile 64", "mix/frank_hi_psm_xs", "100800", "64", "8"),
      ("tile 8", "mix/frank_hi_psm_xs", "100800", "8", "8")]),
    ("OddFFT", "host-prefix threshold",
     [("minT 8", "mix/frank_hi_psm_xs", "100800", "352", "8"),
      ("minT 64", "mix/frank_hi_psm_xs", "100800", "352", "64"),
      ("minT 1", "mix/frank_hi_psm_xs", "100800", "352", "1")]),
    ("OddFFT", "stage order",
     [("large-radix first", "mix/frank_hi_psm_xs", "100800", "352", "8"),
      ("small-radix first", "mix/frank_lo_psm_xs", "100800", "352", "8")]),
    ("OddFFT", "butterfly algorithm",
     [("sym", "r7/sym_psm_xs", "2401", "352", "8"),
      ("winograd", "r7/winograd_psm_xs", "2401", "352", "8"),
      ("direct", "r7/direct_psm_xs", "2401", "352", "8"),
      ("rader", "r7/rader_psm_xs", "2401", "352", "8")]),
    ("OddFFT", "cores",
     [("one core", "r4/direct_ps_xs", "4096", "8", "8"),
      ("forty", "r4/direct_psm_xs", "4096", "8", "8")]),
    ("FFTBench", "cores",
     [("one core", "r4/dit_fs_xs", "262144", "8", "0"),
      ("forty", "r4/dit_fsm_xs", "262144", "8", "0")]),
    ("FFTBench", "cores at the crossover",
     [("one core", "r4/dit_fs_xs", "4096", "8", "0"),
      ("forty", "r4/dit_fsm_xs", "4096", "8", "0")]),
]

CAMPAIGN_CANDIDATES = [
    "./campaign/repeat_campaign.csv",
    "../OddFFT/campaign/repeat_campaign.csv",
    "../FFTBench/campaign/repeat_campaign.csv",
    "./output/repeat_campaign.csv",
    "../OddFFT/output/repeat_campaign.csv",
    "../FFTBench/output/repeat_campaign.csv",
]

MATRIX_CANDIDATES = [
    "./output/matrix_final.csv",
    "../OddFFT/output/matrix_final.csv",
    "../FFTBench/output/matrix_final.csv",
    "./output/matrix.csv.bak_20261207_002844",
    "../OddFFT/output/matrix.csv.bak_20261207_002844",
    "./output/matrix.csv",
    "../OddFFT/output/matrix.csv",
]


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
                r["_npu"] = fnum(r.get("npu_us"))
                r["_cpu"] = fnum(r.get("cpu_us"))
                r["_proc"] = int(r.get("process") or 0)
                r["_run"] = int(r.get("run") or 0)
                rows.append(r)
    return rows


def load_matrix(paths):
    """{(variant, N, tile, min_t): total_us} from the canonical tables."""
    out = {}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") != "PASS":
                    continue
                mint = r.get("min_t")
                if mint is None or mint == "":
                    # the power-of-two table has no host-prefix threshold,
                    # so the same cell is reachable under both spellings
                    mint = "0"
                key = (r.get("variant"), r.get("N"), r.get("tile"), mint)
                t = fnum(r.get("total_us"))
                if t is not None:
                    out[key] = t
                    out[(r.get("variant"), r.get("N"), r.get("tile"), "")] = t
    return out


def sign_test_p(wins, n):
    """Two-sided binomial p-value under H0: p = 0.5."""
    if n <= 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def cell_stats(rows):
    vals = [r["_t"] for r in rows]
    per_proc = {}
    for r in rows:
        per_proc.setdefault(r["_proc"], []).append(r["_t"])
    means = [statistics.mean(v) for v in per_proc.values() if v]
    within = []
    for v in per_proc.values():
        if len(v) > 1:
            within.append(statistics.variance(v))
    return {
        "n": len(vals),
        "mean": statistics.mean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "cv": 100.0 * (statistics.stdev(vals) / statistics.mean(vals)) if len(vals) > 1 else 0.0,
        "median": statistics.median(vals),
        "iqr": pct(vals, 75) - pct(vals, 25),
        "min": min(vals),
        "max": max(vals),
        "between_sd": statistics.stdev(means) if len(means) > 1 else 0.0,
        "within_sd": math.sqrt(sum(within) / len(within)) if within else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description="Summary of the repeat campaign.")
    p.add_argument("--campaign", default=None,
                   help="one or more campaign CSVs, comma separated")
    p.add_argument("--matrix", default=None,
                   help="one or more matrix CSVs, comma separated")
    p.add_argument("--export", default=None)
    args = p.parse_args()

    campaigns = split_paths(args.campaign) or [
        c for c in CAMPAIGN_CANDIDATES if os.path.exists(c)]
    matrices = split_paths(args.matrix) or [
        m for m in MATRIX_CANDIDATES if os.path.exists(m)]

    if not campaigns:
        print("[ERROR] no campaign file found — run repeat_campaign.sh first")
        sys.exit(1)

    rows = load_campaign(campaigns)
    mat = load_matrix(matrices)
    if not rows:
        print("[ERROR] the campaign file holds no usable rows")
        sys.exit(1)

    print("=" * 104)
    print("REPEAT CAMPAIGN SUMMARY")
    print("campaign: %s   (%d timed runs)" % (", ".join(campaigns), len(rows)))
    print("matrix:   %s" % (", ".join(matrices) or "(none found)"))
    print("=" * 104)

    # ---- 1. one cell ------------------------------------------------------
    cells = {}
    for r in rows:
        key = (r.get("project"), r.get("variant"), r.get("N"),
               r.get("tile"), r.get("min_t"), r.get("binding"))
        cells.setdefault(key, []).append(r)

    print("")
    print("--- 1. the uncertainty of one cell")
    print("    project   variant                    N       tile minT  binding     n     mean      sd   cv%   "
          "between within   matrix    verdict")
    export = []
    for key in sorted(cells, key=lambda k: (k[0], k[1], int(k[2]), k[5])):
        proj, var, n, tile, mint, binding = key
        st = cell_stats(cells[key])
        m = (mat.get((var.split("/")[-1], n, tile, mint))
             or mat.get((var.split("/")[-1], n, tile, ""))
             or mat.get((var.split("/")[-1], n, tile, "0")))
        if m is None:
            mtxt, vtxt = "-", ""
        else:
            mtxt = "%.2f" % m
            if m < st["min"]:
                vtxt = "MATRIX BELOW EVERY REPEAT"
            elif m < st["mean"]:
                vtxt = "matrix below the mean"
            else:
                vtxt = "agrees"
        print("    %-8s %-25s %-7s %-5s %-4s %-8s %4d %8.2f %7.2f %5.1f %7.2f %7.2f %10s  %s"
              % (proj, var, n, tile, mint, binding, st["n"], st["mean"], st["sd"],
                 st["cv"], st["between_sd"], st["within_sd"], mtxt, vtxt))
        export.append([proj, var, n, tile, mint, binding, st["n"],
                       "%.3f" % st["mean"], "%.3f" % st["sd"], "%.2f" % st["cv"],
                       "%.3f" % st["median"], "%.3f" % st["iqr"],
                       "%.3f" % st["min"], "%.3f" % st["max"],
                       "%.3f" % st["between_sd"], "%.3f" % st["within_sd"],
                       m if m is not None else "", vtxt])

    # ---- 2. the verdicts --------------------------------------------------
    print("")
    print("--- 2. is the verdict stable? (sign test over the matched runs)")
    print("    project   axis                pair                                  binding     wins      p")
    for proj, axis, members in PAIR_GROUPS:
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                la, va, na, ta, ma = members[i]
                lb, vb, nb, tb, mb = members[j]
                for binding in ("unbound", "bound"):
                    A = {}
                    for r in cells.get((proj, va, na, ta, ma, binding), []):
                        A[(r["_proc"], r["_run"])] = r["_t"]
                    B = {}
                    for r in cells.get((proj, vb, nb, tb, mb, binding), []):
                        B[(r["_proc"], r["_run"])] = r["_t"]
                    keys = sorted(set(A) & set(B))
                    if len(keys) < 3:
                        continue
                    wins = sum(1 for k in keys if A[k] < B[k])
                    pval = sign_test_p(wins, len(keys))
                    print("    %-8s %-18s %-36s %-10s %3d/%-4d %8.2g"
                          % (proj, axis, "%s vs %s" % (la, lb), binding,
                             wins, len(keys), pval))

    if args.export:
        with open(args.export, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["project", "variant", "N", "tile", "min_t", "binding", "n",
                        "mean_us", "sd_us", "cv_percent", "median_us", "iqr_us",
                        "min_us", "max_us", "between_process_sd_us",
                        "within_process_sd_us", "matrix_us", "matrix_verdict"])
            for row in export:
                w.writerow(row)
        print("")
        print("written: %s" % args.export)


if __name__ == "__main__":
    main()

