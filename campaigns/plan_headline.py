#!/usr/bin/env python3
"""Plan of the headline campaign: the best cell at every measured length.

For each length the fastest PASSing cell of the canonical matrix is taken,
across both projects (the same rule cross_impl.py applies), and printed as:

    N  project  impl/variant  tile  min_t  matrix_total_us

The matrix draw is printed only for comparison; the campaign re-measures the
cell rather than trusting it.

    python3 plan_headline.py [--root ..]
"""
import argparse
import csv
import os


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def best_per_n(rows):
    best = {}
    for r in rows:
        if (r.get("status") or "").strip().upper() != "PASS":
            continue
        try:
            t = float(r["total_us"])
            n = int(r["N"])
        except (KeyError, TypeError, ValueError):
            continue
        if n not in best or t < best[n]["total_us"]:
            best[n] = {
                "total_us": t,
                "impl": (r.get("impl") or "").strip(),
                "variant": (r.get("variant") or "").strip(),
                "tile": (r.get("tile") or "").strip(),
                "min_t": (r.get("min_t") or "0").strip() or "0",
            }
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)) + "/..")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    plan = {}
    for proj in ("OddFFT", "FFTBench"):
        d = os.path.join(root, proj, "output")
        rows = load(os.path.join(d, "matrix_final.csv"))
        if not rows:
            rows = load(os.path.join(d, "matrix.csv"))
        if not rows:
            print("[WARN ] no matrix for %s" % proj, file=__import__("sys").stderr)
            continue
        for n, c in best_per_n(rows).items():
            c["project"] = proj
            if n not in plan or c["total_us"] < plan[n]["total_us"]:
                plan[n] = c
    for n in sorted(plan):
        c = plan[n]
        print("%d\t%s\t%s/%s\t%s\t%s\t%.2f" % (
            n, c["project"], c["impl"], c["variant"], c["tile"], c["min_t"],
            c["total_us"]))
    print("[INFO ] %d lengths in the plan" % len(plan), file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
