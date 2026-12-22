#!/usr/bin/env python3
"""Report of the headline campaign: every implementation under one protocol.

Reads campaign/headline/headline_campaign.csv and writes

    campaign/headline/headline_report.csv      one row per length
    campaign/headline/headline_report.md       the same, as a table

Every implementation is summarised by the median of its runs, the ratios are
formed from those medians, and the extremes of the same runs give the bounds.
The geometric mean is printed next to the figure the thesis currently quotes,
which was formed from a single draw on one side of the ratio.

    python3 11_headline_report.py
"""
import argparse
import csv
import math
import os
import statistics
from collections import defaultdict

SOURCES = ("mindspore", "numpy", "torch_npu", "torch_npu_fft")


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    if not xs:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=os.path.join(root, "campaign/headline"))
    ap.add_argument("--single-draw",
                    default=os.path.join(root, "OddFFT/output/cross_implementation.csv"))
    args = ap.parse_args()

    rows = load(os.path.join(args.campaign, "headline_campaign.csv"))
    if not rows:
        print("[ERROR ] no campaign rows -- run 10_headline.py first")
        return 1

    groups = defaultdict(list)
    meta = {}
    for r in rows:
        try:
            t = float(r["total_us"])
            n = int(r["N"])
        except (TypeError, ValueError, KeyError):
            continue
        groups[(n, r["source"])].append(t)
        meta.setdefault(n, {"project": r["project"], "variant": r["variant"],
                            "tile": r["tile"], "floor": r["min_t"]})

    out = []
    for n in sorted({n for n, _ in groups}):
        k = stats(groups.get((n, "kernel"), []))
        if not k:
            continue
        m = meta[n]
        row = {"N": n, "project": m["project"], "variant": m["variant"],
               "tile": m["tile"], "floor": m["floor"],
               "kernel_n": k["n"], "kernel_median_us": "%.2f" % k["median"],
               "kernel_sd_us": "%.2f" % k["sd"], "kernel_iqr_us": "%.2f" % k["iqr"],
               "kernel_min_us": "%.2f" % k["min"], "kernel_max_us": "%.2f" % k["max"]}
        st = {}
        for name in SOURCES:
            s = stats(groups.get((n, name), []))
            st[name] = s
            row[name + "_n"] = s["n"] if s else 0
            row[name + "_median_us"] = "%.2f" % s["median"] if s else ""
            row[name + "_sd_us"] = "%.2f" % s["sd"] if s else ""

        def ratio(a, b):
            if a and b and b["median"] > 0:
                return b["median"] / a["median"]
            return None

        r_km = ratio(k, st["mindspore"])
        r_kn = ratio(k, st["numpy"])
        r_mn = ratio(st["mindspore"], st["numpy"])
        r_kt = ratio(k, st["torch_npu"])
        r_kf = ratio(k, st["torch_npu_fft"])
        row["kernel_vs_mindspore"] = "%.4f" % r_km if r_km else ""
        row["kernel_vs_numpy"] = "%.4f" % r_kn if r_kn else ""
        row["mindspore_vs_numpy"] = "%.4f" % r_mn if r_mn else ""
        row["kernel_vs_torch_npu"] = "%.4f" % r_kt if r_kt else ""
        row["kernel_vs_torch_npu_fft"] = "%.4f" % r_kf if r_kf else ""
        if st["mindspore"] and st["numpy"] and st["mindspore"]["min"] and st["numpy"]["max"]:
            row["mindspore_vs_numpy_bounds"] = "%.4f-%.4f" % (
                st["numpy"]["min"] / st["mindspore"]["max"],
                st["numpy"]["max"] / st["mindspore"]["min"])
        else:
            row["mindspore_vs_numpy_bounds"] = ""
        out.append(row)

    single = {}
    for r in load(args.single_draw):
        try:
            single[int(r["N"])] = r
        except (TypeError, ValueError, KeyError):
            pass

    csv_path = os.path.join(args.campaign, "headline_report.csv")
    if out:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)

    print("=" * 128)
    print("HEADLINE TABLE FROM MATCHED REPEATS")
    print("=" * 128)
    hdr = ("%-8s %-26s %10s %10s %10s %10s %8s %8s %8s"
           % ("N", "variant", "kernel", "MindSpore", "NumPy", "torch_npu",
              "k/MS", "k/NP", "k/TN"))
    print(hdr)
    print("-" * len(hdr))
    for r in out:
        print("%-8s %-26s %10s %10s %10s %10s %8s %8s %8s" % (
            r["N"], (r["variant"] + " t" + r["tile"])[:26],
            r["kernel_median_us"], r["mindspore_median_us"],
            r["numpy_median_us"], r["torch_npu_median_us"],
            r["kernel_vs_mindspore"], r["kernel_vs_numpy"],
            r["kernel_vs_torch_npu"]))

    print("")
    for key, label in (("kernel_vs_mindspore", "this work vs MindSpore"),
                       ("kernel_vs_numpy", "this work vs NumPy"),
                       ("mindspore_vs_numpy", "MindSpore vs NumPy"),
                       ("kernel_vs_torch_npu", "this work vs torch_npu"),
                       ("kernel_vs_torch_npu_fft", "this work vs torch_npu (fft only)")):
        vals, sgl = [], []
        for r in out:
            try:
                vals.append(float(r[key]))
                sgl.append(float(single.get(r["N"], {}).get(key)))
            except (TypeError, ValueError, KeyError):
                pass
        if not vals:
            continue
        wins = sum(1 for v in vals if v > 1.0)
        print("[GEO  ] %-34s %6.3f over %d lengths (this side faster at %d)"
              % (label, geo(vals), len(vals), wins))
        if sgl:
            print("[SINGLE] %-32s the single-draw table gives %6.3f"
                  % (label, geo(sgl)))

    md_path = os.path.join(args.campaign, "headline_report.md")
    if out:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# The headline table under one repeat protocol\n\n")
            f.write("Every column is the median of the same number of timed "
                    "runs of the same input, in the same session.\n\n")
            f.write("| N | variant | this work (us) | MindSpore (us) | "
                    "NumPy (us) | torch_npu (us) | this work vs MindSpore | "
                    "this work vs NumPy | this work vs torch_npu |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for r in out:
                f.write("| %s | %s t%s | %s | %s | %s | %s | %s | %s | %s |\n" % (
                    r["N"], r["variant"], r["tile"], r["kernel_median_us"],
                    r["mindspore_median_us"], r["numpy_median_us"],
                    r["torch_npu_median_us"], r["kernel_vs_mindspore"],
                    r["kernel_vs_numpy"], r["kernel_vs_torch_npu"]))
    print("")
    print("written: %s" % csv_path)
    print("written: %s" % md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
