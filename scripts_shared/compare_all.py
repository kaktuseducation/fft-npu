#!/usr/bin/python3
# coding=utf-8
#
# compare_all.py — merge this work's kernel matrix with all three baselines
# (NumPy, MindSpore, SiP) into one table, one row per N. Run from inside
# FFTBench/ or OddFFT/ after sweep_baselines.sh + sip_baselines.sh have both
# been run on the SAME machine/session (that's the point of redoing this on
# one instance instead of citing SiP from elsewhere).
#
# Usage:
#   python3 ../scripts_shared/compare_all.py
#   python3 ../scripts_shared/compare_all.py --matrix output/matrix_final.csv
#
# Output: output/compare_all.csv, plus a short printed summary.

import argparse
import csv
import statistics as stats


def mean_by_n(path, n_col="N", time_col=None, impl_filter=None, impl_col="impl"):
    by_n = {}
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if impl_filter and row.get(impl_col) != impl_filter:
                    continue
                try:
                    n = int(row[n_col])
                    t = float(row[time_col])
                except (KeyError, ValueError):
                    continue
                by_n.setdefault(n, []).append(t)
    except FileNotFoundError:
        return {}
    return {n: stats.mean(v) for n, v in by_n.items()}


def kernel_best_by_n(matrix_path):
    """This work's best (minimum total_us) variant at each N, PASS only."""
    by_n = {}
    try:
        with open(matrix_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("status") != "PASS":
                    continue
                try:
                    n = int(row["N"])
                    t = float(row["total_us"])
                except (KeyError, ValueError):
                    continue
                if n not in by_n or t < by_n[n]:
                    by_n[n] = t
    except FileNotFoundError:
        return {}
    return by_n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="output/matrix.csv")
    p.add_argument("--numpy", default="output/numpy_baseline.csv")
    p.add_argument("--mindspore", default="output/mindspore_baseline.csv")
    p.add_argument("--sip", default="output/sip_baseline.csv")
    p.add_argument("--out", default="output/compare_all.csv")
    args = p.parse_args()

    kernel = kernel_best_by_n(args.matrix)
    numpy_ = mean_by_n(args.numpy, time_col="total_avg_us")
    mindspore = mean_by_n(args.mindspore, time_col="total_avg_us")
    sip = mean_by_n(args.sip, time_col="total_avg_us")

    ns = sorted(set(kernel) | set(numpy_) | set(mindspore) | set(sip))
    if not ns:
        print("[WARN] no data found in any of the four sources — check paths/N.")
        return

    rows = []
    for n in ns:
        k, np_, ms, sp = kernel.get(n), numpy_.get(n), mindspore.get(n), sip.get(n)
        row = {
            "N": n,
            "this_work_us": "%.2f" % k if k else "",
            "numpy_us": "%.2f" % np_ if np_ else "",
            "mindspore_us": "%.2f" % ms if ms else "",
            "sip_us": "%.2f" % sp if sp else "",
            "this_work_vs_sip": "%.4f" % (sp / k) if (k and sp) else "",
            "this_work_vs_mindspore": "%.4f" % (ms / k) if (k and ms) else "",
            "this_work_vs_numpy": "%.4f" % (np_ / k) if (k and np_) else "",
            "sip_vs_mindspore": "%.4f" % (ms / sp) if (sp and ms) else "",
            "sip_vs_numpy": "%.4f" % (np_ / sp) if (sp and np_) else "",
        }
        rows.append(row)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'N':>8}  {'this work':>10}  {'NumPy':>10}  {'MindSpore':>10}  {'SiP':>10}   this/SiP  this/MS  this/NumPy")
    for row in rows:
        def g(k):
            return row[k] if row[k] else "---"
        print(f"{row['N']:>8}  {g('this_work_us'):>10}  {g('numpy_us'):>10}  "
              f"{g('mindspore_us'):>10}  {g('sip_us'):>10}   "
              f"{g('this_work_vs_sip'):>7}  {g('this_work_vs_mindspore'):>6}  {g('this_work_vs_numpy'):>8}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
