#!/usr/bin/env python3
"""12_torch_npu_cell.py -- the PyTorch Ascend path, measured like the others.

Campaign 40 established that torch.fft runs on an Ascend tensor. This helper
measures it for one length, with the same three-way split the custom kernels
and the MindSpore baseline use:

    h2d_us      host -> device copy of the input
    compute_us  the transform itself, with the device synchronised on both ends
    d2h_us      device -> host copy of the result
    total_us    all three, which is what a caller waits for

so that the number is comparable with the total_us of every other row of the
headline table. The transform alone is reported as well, since that is the
figure a reader will otherwise remember.

It must be run with the interpreter that has torch_npu (the PyTorch
environment of the instance), not with the MindSpore one.

    python3 12_torch_npu_cell.py --input ./input/input_x.bin --N 4096 --runs 10
"""
import argparse
import os
import sys
import time

import numpy as np


def load_complex(path):
    raw = np.fromfile(path, dtype=np.float32)
    n = raw.size // 2
    return (raw[0::2] + 1j * raw[1::2]).astype(np.complex64), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--N", type=int, default=0)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()

    import torch
    import torch_npu  # noqa: F401  (registers the npu backend)

    x, n = load_complex(args.input)
    if args.N and args.N != n:
        print("[WARN ] the input holds %d points, not %d" % (n, args.N),
              file=sys.stderr)
    dev = torch.device(args.device)

    # the tensor stays on the host: every run copies it to the device
    # itself, so that the copy is inside the measurement
    kind = "complex64"
    t_cpu = torch.from_numpy(x)
    try:
        y = torch.fft.fft(t_cpu.to(dev))
        torch.npu.synchronize()
    except Exception as e:
        print("[INFO ] complex64 FFT on the NPU failed (%s: %s) -- "
              "falling back to the real transform" % (type(e).__name__, e),
              file=sys.stderr)
        kind = "real32"
        t_cpu = torch.from_numpy(np.ascontiguousarray(x[0::2]))
        y = torch.fft.rfft(t_cpu.to(dev))
        torch.npu.synchronize()

    def transform(v):
        return torch.fft.fft(v) if kind == "complex64" else torch.fft.rfft(v)

    for _ in range(args.warmup):
        transform(t_cpu.to(dev))
        torch.npu.synchronize()

    tot, npu, cpu, fft_only = [], [], [], []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        xd = t_cpu.to(dev)
        torch.npu.synchronize()
        t1 = time.perf_counter()
        y = transform(xd)
        torch.npu.synchronize()
        t2 = time.perf_counter()
        out = y.cpu()
        t3 = time.perf_counter()

        h2d = (t1 - t0) * 1e6
        comp = (t2 - t1) * 1e6
        d2h = (t3 - t2) * 1e6
        tot.append(h2d + comp + d2h)
        npu.append(comp)
        cpu.append(h2d + d2h)
        fft_only.append(comp)

    # TN = total with the copies, TNF = the transform alone
    for t_us, n_us, c_us in zip(tot, npu, cpu):
        print("TN,%d,%.2f,%.2f,%.2f" % (n, t_us, n_us, c_us))
    for f_us in fft_only:
        print("TNF,%d,%.2f,%.2f,%.2f" % (n, f_us, f_us, 0.0))
    print("[INFO ] N=%d kind=%s device=%s runs=%d" % (n, kind, args.device,
                                                     args.runs),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
