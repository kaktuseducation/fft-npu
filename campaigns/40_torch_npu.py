#!/usr/bin/env python3
"""Campaign 40 -- the second vendor path: PyTorch on Ascend (torch_npu).

Section 6.12 of the thesis lists, among the gaps in the comparison, that the
PyTorch Ascend backend (torch_npu) was not measured, and that this is a gap
rather than an observation about its speed. This settles it either way: it
runs torch.fft on an NPU tensor, times it, and records what happened. A
backend that cannot run the transform, or that silently runs it on the
host, is a result as well.

    python3 40_torch_npu.py --N 262144 --runs 20

Output: campaign/torch_npu/torch_npu_probe.json and .md
"""
import argparse
import json
import os
import statistics
import time


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=262144)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(root, "campaign/torch_npu"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    result = {"N": args.N, "runs": args.runs, "torch": None, "torch_npu": None,
              "npu": None, "cpu": None, "notes": []}

    try:
        import torch
        result["torch"] = torch.__version__
    except Exception as e:
        result["notes"].append("torch is not installed: %s" % e)
        print("[ERROR] torch is not installed -- pip install torch")
    has_npu = False
    if result["torch"]:
        try:
            import torch_npu
            has_npu = True
            result["torch_npu"] = getattr(torch_npu, "__version__", "installed")
        except Exception as e:
            result["notes"].append("torch_npu is not installed: %s" % e)
            print("[WARN ] torch_npu is not installed -- pip install torch_npu")

    if not result["torch"]:
        with open(os.path.join(args.out, "torch_npu_probe.json"), "w") as f:
            json.dump(result, f, indent=1)
        return 1

    import torch
    torch.manual_seed(0)
    x = torch.randn(args.N, dtype=torch.float32)
    x = torch.complex(x, torch.randn(args.N, dtype=torch.float32))

    def measure(device, label):
        entry = {"device": label, "ok": False, "times_us": [], "error": None,
                 "output_device": None}
        try:
            xv = x.to(device)
            for _ in range(args.warmup):
                y = torch.fft.fft(xv)
            if device.startswith("npu"):
                torch.npu.synchronize()
            for _ in range(args.runs):
                t0 = time.perf_counter()
                y = torch.fft.fft(xv)
                if device.startswith("npu"):
                    torch.npu.synchronize()
                t1 = time.perf_counter()
                entry["times_us"].append((t1 - t0) * 1e6)
            entry["ok"] = True
            entry["output_device"] = str(y.device)
            vals = entry["times_us"]
            entry["median_us"] = statistics.median(vals)
            entry["sd_us"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
            print("[OK   ] %-8s median %12.2f us  sd %10.2f  output on %s" %
                  (label, entry["median_us"], entry["sd_us"], entry["output_device"]))
        except Exception as e:
            entry["error"] = "%s: %s" % (type(e).__name__, e)
            print("[FAIL ] %-8s %s" % (label, entry["error"]))
        return entry

    if has_npu:
        result["npu"] = measure("npu:0", "npu:0")
    result["cpu"] = measure("cpu", "cpu")

    if result["npu"] and result["npu"]["ok"]:
        if not str(result["npu"]["output_device"]).startswith("npu"):
            result["notes"].append(
                "torch.fft ran but the output came back on %s -- the NPU path "
                "did not take" % result["npu"]["output_device"])
    if result["npu"] and not result["npu"]["ok"]:
        result["notes"].append(
            "torch.fft on an NPU tensor is not supported by this build: "
            "%s" % result["npu"]["error"])

    json_path = os.path.join(args.out, "torch_npu_probe.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=1)
    md_path = os.path.join(args.out, "torch_npu_probe.md")
    with open(md_path, "w") as f:
        f.write("# The PyTorch Ascend path\n\n")
        f.write("- torch: %s\n" % result["torch"])
        f.write("- torch_npu: %s\n" % result["torch_npu"])
        f.write("- N = %d, %d timed runs\n\n" % (args.N, args.runs))
        f.write("| device | median (us) | sd (us) | output device | error |\n")
        f.write("|---|---|---|---|---|\n")
        for label in ("npu", "cpu"):
            e = result.get(label)
            if not e:
                continue
            f.write("| %s | %s | %s | %s | %s |\n" % (
                e["device"],
                ("%.2f" % e["median_us"]) if e["ok"] else "-",
                ("%.2f" % e["sd_us"]) if e["ok"] else "-",
                e["output_device"] or "-", e["error"] or "-"))
        if result["notes"]:
            f.write("\n## Notes\n\n")
            for n in result["notes"]:
                f.write("- %s\n" % n)
    print("")
    print("written: %s" % json_path)
    print("written: %s" % md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
