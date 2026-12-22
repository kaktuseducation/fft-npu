#!/usr/bin/env python3
"""Campaign 30 -- the host reference libraries: NumPy, FFTW3 and Intel MKL.

The thesis says, in Section 6.12, that no FFTW and no Intel MKL build was
measured, and therefore that "a tuned host CPU library" can only be a
statement about NumPy. This measures them, on the same input file, with the
same timing code, in the same process, so that the statement can be made
about the libraries themselves.

    python3 30_host_libs.py --input ../OddFFT/input/input_x.bin --runs 20

FFTW is loaded through ctypes, so no build step is needed; MKL comes from
the Intel wheels (pip install mkl mkl_fft). A library that is not installed
is reported as absent -- the script never silently measures something else.

Output: campaign/host/host_libs.csv and campaign/host/host_libs.md
"""
import argparse
import ctypes
import csv
import os
import statistics
import time


def load_complex(path):
    import numpy as np
    raw = np.fromfile(path, dtype=np.float32)
    n = raw.size // 2
    return raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64), n


def time_it(fn, x, warmup, runs):
    for _ in range(warmup):
        fn(x)
    vals = []
    out = None
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn(x)
        t1 = time.perf_counter()
        vals.append((t1 - t0) * 1e6)
    return vals, out


def bench_numpy(x, warmup, runs):
    import numpy as np
    xc = x.astype(np.complex64)
    return time_it(lambda v: np.fft.fft(v), xc, warmup, runs), "numpy pocketfft"


def fftw_search_dirs():
    """Where a FFTW without root may live.

    The instance has no sudo, so apt is not an option; the conda-forge build
    is used instead and puts the shared object into the environment's lib
    directory. FFTW_LIB_DIR overrides the search.
    """
    dirs = []
    v = os.environ.get("FFTW_LIB_DIR", "")
    if v:
        dirs.extend(d for d in v.split(os.pathsep) if d)
    for env in ("CONDA_PREFIX", "CONDA_PREFIX_1"):
        p = os.environ.get(env)
        if p:
            dirs.append(os.path.join(p, "lib"))
    return dirs


def bench_fftw(x, warmup, runs):
    import numpy as np
    names = ["libfftw3f.so.3", "libfftw3.so.3", "libfftw3f.so", "libfftw3.so"]
    lib = None
    single = False
    for d in fftw_search_dirs():
        for name in names:
            path = os.path.join(d, name)
            if not os.path.exists(path):
                continue
            try:
                lib = ctypes.CDLL(path)
                single = "3f" in name
                break
            except OSError:
                continue
        if lib is not None:
            break
    if lib is None:
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                single = "3f" in name
                break
            except OSError:
                continue
    if lib is None:
        return None, ("libfftw3 not found; install it without root with "
                      "conda install -c conda-forge fftw, or point "
                      "FFTW_LIB_DIR at the directory that holds it")
    n = x.size
    # the single-precision library exports fftwf_* and the double-precision
    # one fftw_*; calling the wrong set raises "undefined symbol"
    prefix = "fftwf" if single else "fftw"
    plan_dft_1d = getattr(lib, prefix + "_plan_dft_1d")
    execute = getattr(lib, prefix + "_execute")
    destroy = getattr(lib, prefix + "_destroy_plan")
    if single:
        dtype = np.complex64
    else:
        dtype = np.complex128
    plan_dft_1d.restype = ctypes.c_void_p
    plan_dft_1d.argtypes = [ctypes.c_int, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_int]
    execute.argtypes = [ctypes.c_void_p]
    destroy.argtypes = [ctypes.c_void_p]
    buf_in = np.empty(n, dtype=dtype)
    buf_out = np.empty(n, dtype=dtype)
    plan = plan_dft_1d(n, buf_in.ctypes.data, buf_out.ctypes.data,
                       -1, 64)   # FFTW_FORWARD, FFTW_ESTIMATE
    if not plan:
        return None, "%s_plan_dft_1d failed" % prefix

    def run(v):
        buf_in[:] = v.astype(dtype)
        execute(plan)
        return buf_out.copy()

    vals, out = time_it(run, x, warmup, runs)
    destroy(plan)
    return (vals, out), "fftw3%s" % (" (single precision)" if single else "")


def bench_mkl(x, warmup, runs):
    try:
        import mkl_fft
    except Exception as e:
        return None, "mkl_fft not installed (%s); pip install mkl mkl_fft" % e
    xc = x.astype(np.complex64)
    return time_it(lambda v: mkl_fft.fft(v), xc, warmup, runs), "mkl_fft"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(root, "OddFFT/input/input_x.bin"))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(root, "campaign/host"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not os.path.exists(args.input):
        print("[ERROR] %s not found -- generate an input first" % args.input)
        return 1
    x, n = load_complex(args.input)
    print("[INFO ] N = %d, %d timed runs per library" % (n, args.runs))

    ref = None
    rows = []
    notes = []
    for name, fn in (("numpy", bench_numpy), ("fftw3", bench_fftw), ("mkl", bench_mkl)):
        try:
            res, note = fn(x, args.warmup, args.runs)
        except Exception as e:
            res, note = None, "failed: %s" % e
        if res is None:
            print("[SKIP ] %-6s %s" % (name, note))
            notes.append((name, note))
            continue
        vals, out = res
        vals_s = sorted(vals)
        med = statistics.median(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        if ref is None:
            ref = out
            err = 0.0
        else:
            err = float(abs(out - ref).max())
        print("[OK   ] %-6s median %10.2f us  sd %8.2f  (cv %.2f%%)  %s  max err vs numpy %.3g"
              % (name, med, sd, 100.0 * sd / med if med else 0.0, note, err))
        rows.append({"library": name, "N": n, "runs": len(vals),
                     "mean_us": "%.2f" % (sum(vals) / len(vals)),
                     "median_us": "%.2f" % med, "sd_us": "%.2f" % sd,
                     "min_us": "%.2f" % vals_s[0],
                     "max_us": "%.2f" % vals_s[-1],
                     "cv_percent": "%.2f" % (100.0 * sd / med if med else 0.0),
                     "max_abs_err_vs_numpy": "%.3g" % err,
                     "note": note})
        notes.append((name, note))

    csv_path = os.path.join(args.out, "host_libs.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    md_path = os.path.join(args.out, "host_libs.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Host FFT libraries on the same input\n\n")
        f.write("| library | median (us) | sd (us) | cv % | max abs error vs NumPy | note |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| %s | %s | %s | %s | %s | %s |\n" % (
                r["library"], r["median_us"], r["sd_us"], r["cv_percent"],
                r["max_abs_err_vs_numpy"], r["note"]))
        for name, note in notes:
            if name not in [r["library"] for r in rows]:
                f.write("\n- %s: %s\n" % (name, note))
    print("")
    print("written: %s" % csv_path)
    print("written: %s" % md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
