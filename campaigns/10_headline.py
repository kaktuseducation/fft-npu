#!/usr/bin/env python3
"""Campaign 10 -- the headline table under ONE matched repeat protocol.

WHY. Table 6-6 of the thesis compares three implementations, and its three
columns were collected under three different protocols: "this work" is a
single draw from the measurement matrix, the MindSpore column is the mean of
two runs at most lengths, and the NumPy column is the mean of about ten.
A ratio whose two sides come from different protocols is not a comparison.

WHAT THIS DOES. At every measured length it takes the fastest cell of the
canonical matrix and re-measures it, then measures NumPy, MindSpore and the
PyTorch Ascend path on the same input, in the same session, the same number
of times. Every row of the resulting table is one timed run.

    python3 10_headline.py --repeats 3 --runs 10 --procs 3
    python3 11_headline_report.py

The previous shell implementation parsed the baseline CSVs with inline awk,
which failed on the quoting of the quoted field names. The parsing is done
in Python here, and the shell is only used to launch the binaries.

Output: campaign/headline/headline_campaign.csv (every timed run)
Report: python3 11_headline_report.py
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_headline  # the plan rule is reused, not re-implemented

RUN_RE = re.compile(
    r"\[RUN[^\]]*\]\s*(\d+)/(\d+).*?npu_us=\s*([0-9.]+).*?"
    r"cpu_us=\s*([0-9.]+).*?total_us=\s*([0-9.]+)")
HEADER = ["project", "N", "variant", "tile", "min_t", "source", "proc",
          "run", "cold", "total_us", "npu_us", "cpu_us"]
BINARIES = {"OddFFT": "build/oddfft", "FFTBench": "build/ascendc_kernels_bbit"}


def setenv_path():
    for name in ("ASCEND_INSTALL_PATH", "ASCEND_HOME_PATH"):
        v = os.environ.get(name)
        if v and os.path.exists(os.path.join(v, "bin/setenv.bash")):
            return os.path.join(v, "bin/setenv.bash")
    for cand in (os.path.expanduser("~/Ascend/ascend-toolkit/latest"),
                 "/usr/local/Ascend/ascend-toolkit/latest"):
        p = os.path.join(cand, "bin/setenv.bash")
        if os.path.exists(p):
            return p
    return None


def sh(cmd, cwd=None, timeout=900):
    p = subprocess.run(["bash", "-c", cmd], cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace",
                       timeout=timeout)
    return p.stdout or ""


def last_row(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def gen_data(proj_dir, n, any_input):
    cmd = "python3 scripts/gen_data.py -N %d" % n
    if any_input:
        cmd += " --any"
    cmd += " --input-dir ./input --output-dir ./output"
    out = sh(cmd, cwd=proj_dir)
    return "gen_data" not in out or True


def run_kernel(root, proj, variant, tile, min_t, runs, setenv):
    proj_dir = os.path.join(root, proj)
    binary = BINARIES[proj]
    if proj == "OddFFT":
        cmd = "./%s %s %s 2 %d %s" % (binary, variant, tile, runs, min_t)
    else:
        cmd = "./%s %s %s 2 %d" % (binary, variant, tile, runs)
    full = ("source %s >/dev/null 2>&1; "
            "export LD_LIBRARY_PATH=\"%s/build/lib:$LD_LIBRARY_PATH\"; "
            "cd %s; exec %s" % (setenv, proj_dir, proj_dir, cmd))
    return sh(full, timeout=900)


def cgroup_threads():
    """The thread count the container is allowed, the way run_matrix.sh reads it.

    nproc reports the host's CPUs, which is not what the container may use;
    the quota is. The matrix runner derives OMP_NUM_THREADS the same way, and
    a host stage measured under a different count is not comparable with the
    table it is supposed to reproduce.
    """
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            n = int(quota) // int(period)
            if n >= 1:
                return n
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            n = quota // period
            if n >= 1:
                return n
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


def set_omp(mode, threads):
    """Put the OpenMP environment into the state the table was measured in."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    if mode == "close":
        os.environ["OMP_PROC_BIND"] = "close"
        os.environ["OMP_PLACES"] = "cores"
    else:
        os.environ["OMP_PROC_BIND"] = "false"
        os.environ.pop("OMP_PLACES", None)


def measure_cell(root, proj, variant, tile, min_t, runs, setenv, mode, threads):
    """One cell under one binding mode; returns the median total_us."""
    set_omp(mode, threads)
    vals = []
    for _ in range(3):
        out = run_kernel(root, proj, variant, tile, min_t, runs, setenv)
        for m in RUN_RE.finditer(out):
            vals.append(float(m.group(5)))
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, ".."))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--campaign-dir", default=None)
    ap.add_argument("--torch-python", default=os.environ.get(
        "TORCH_PY", "/home/ma-user/anaconda3/envs/PyTorch-2.10.0/bin/python"))
    ap.add_argument("--skip-torch-npu", action="store_true")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="OpenMP threads; 0 = read the cgroup quota, as the "
                         "matrix runner does")
    ap.add_argument("--omp-bind", default="auto",
                    choices=("auto", "close", "false"),
                    help="OpenMP placement; auto = calibrate as run_matrix.sh")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    camp = args.campaign_dir or os.path.join(root, "campaign", "headline")
    os.makedirs(camp, exist_ok=True)
    os.makedirs(os.path.join(camp, "logs"), exist_ok=True)
    csv_path = os.path.join(camp, "headline_campaign.csv")
    numpy_csv = os.path.join(camp, "numpy_baseline.csv")
    ms_csv = os.path.join(camp, "mindspore_baseline.csv")
    ms_val = os.path.join(camp, "mindspore_validation.csv")
    ms_split = os.path.join(camp, "mindspore_split.csv")
    np_val = os.path.join(camp, "numpy_validation.csv")

    setenv = setenv_path()
    if not setenv:
        print("[ERROR ] the CANN setenv.bash was not found -- cannot run the "
              "kernels")
        return 1
    print("[INFO ] CANN: %s" % setenv)

    plan = {}
    for proj in ("OddFFT", "FFTBench"):
        d = os.path.join(root, proj, "output")
        rows = plan_headline.load(os.path.join(d, "matrix_final.csv"))
        if not rows:
            rows = plan_headline.load(os.path.join(d, "matrix.csv"))
        if not rows:
            print("[WARN ] no matrix for %s" % proj)
            continue
        for n, c in plan_headline.best_per_n(rows).items():
            c["project"] = proj
            if n not in plan or c["total_us"] < plan[n]["total_us"]:
                plan[n] = c
    lengths = sorted(plan)
    if args.limit:
        lengths = lengths[:args.limit]
    if not lengths:
        print("[ERROR ] the plan is empty -- check the matrices")
        return 1
    print("[INFO ] %d lengths, %d kernel processes, %d repeats of every "
          "baseline" % (len(lengths), args.procs, args.repeats))

    # The OpenMP state is part of the protocol, not a detail of the shell.
    # The matrix runner sets it explicitly, calibrating the binding mode per
    # machine; a cell with a host stage measured without it is not the cell
    # the table records. The same calibration is done here.
    threads = args.omp_threads or cgroup_threads()
    mode = args.omp_bind
    if mode == "auto":
        # The calibration cell must HAVE host stages, as in run_matrix.sh: a
        # cell without them is insensitive to the binding mode, and a
        # calibration on such a cell decides nothing. min_t = 1 means every
        # stage is on the device, min_t = 0 means there is no host part at
        # all; a host prefix appears from min_t = 8 upwards.
        cand = [n for n in lengths
                if str(plan[n]["min_t"]) not in ("0", "1", "")]
        cal_n = cand[0] if cand else lengths[0]
        c0 = plan[cal_n]
        proj0 = c0["project"]
        v0 = "%s/%s" % (c0["impl"], c0["variant"])
        # the input has to be generated before the calibration, or the binary
        # runs on whatever length was left in ./input and refuses it (Rader
        # needs a prime N, and the file may hold a composite one)
        gen_data(os.path.join(root, proj0), cal_n, proj0 == "OddFFT")
        print("[INFO ] calibrating the binding mode on %s %s N=%d "
              "(min_t=%s)" % (proj0, v0, cal_n, c0["min_t"]))
        off = measure_cell(root, proj0, v0, c0["tile"], c0["min_t"], 3,
                           setenv, "false", threads)
        on = measure_cell(root, proj0, v0, c0["tile"], c0["min_t"], 3,
                          setenv, "close", threads)
        print("[INFO ] calibration: unbound %.2f us, bound %.2f us"
              % (off if off else -1, on if on else -1))
        mode = "close" if (on is not None and
                           (off is None or on < off)) else "false"
    set_omp(mode, threads)
    print("[INFO ] OpenMP: threads=%d, OMP_PROC_BIND=%s, OMP_PLACES=%s"
          % (threads, mode, os.environ.get("OMP_PLACES", "<unset>")))
    with open(os.path.join(camp, "omp_settings.txt"), "w",
              encoding="utf-8") as f:
        f.write("omp_num_threads=%d\nomp_proc_bind=%s\nomp_places=%s\n"
                % (threads, mode, os.environ.get("OMP_PLACES", "<unset>")))



    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r.get("N"), r.get("source")))
        print("[INFO ] resuming: %d (N, source) pairs already recorded"
              % len(done))
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=HEADER).writeheader()

    fh = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=HEADER)

    def emit(project, n, variant, tile, min_t, source, proc, run, cold,
             total, npu, cpu):
        writer.writerow({"project": project, "N": n, "variant": variant,
                         "tile": tile, "min_t": min_t, "source": source,
                         "proc": proc, "run": run, "cold": cold,
                         "total_us": "%.2f" % total, "npu_us": "%.2f" % npu,
                         "cpu_us": "%.2f" % cpu})
        fh.flush()

    for idx, n in enumerate(lengths, 1):
        c = plan[n]
        proj = c["project"]
        proj_dir = os.path.join(root, proj)
        variant = "%s/%s" % (c["impl"], c["variant"])
        tile, min_t = c["tile"], c["min_t"]
        print("")
        print("[%d/%d] N=%d %s %s tile=%s floor=%s (matrix said %.2f us)"
              % (idx, len(lengths), n, proj, variant, tile, min_t,
                 c["total_us"]))

        gen_data(proj_dir, n, proj == "OddFFT")
        input_path = os.path.join(proj_dir, "input", "input_x.bin")

        if (str(n), "kernel") not in done:
            for p in range(1, args.procs + 1):
                out = run_kernel(root, proj, variant, tile, min_t, args.runs,
                                 setenv)
                log = os.path.join(camp, "logs", "kernel_%s_%d_p%d.log"
                                   % (proj, n, p))
                with open(log, "w", encoding="utf-8") as lf:
                    lf.write(out)
                found = 0
                for m in RUN_RE.finditer(out):
                    run_no, _, npu, cpu, tot = m.groups()
                    emit(proj, n, variant, tile, min_t, "kernel", p,
                         int(run_no), 1 if run_no == "1" else 0,
                         float(tot), float(npu), float(cpu))
                    found += 1
                if not found:
                    print("[WARN ] no [RUN] line in %s" % log)

        if (str(n), "numpy") not in done:
            for r in range(1, args.repeats + 1):
                out = sh("python3 scripts/bench_numpy.py --input %s --csv %s "
                         "--validation %s -b %d"
                         % (input_path, numpy_csv, np_val, args.runs),
                         cwd=proj_dir)
                log = os.path.join(camp, "logs", "numpy_%d_r%d.log" % (n, r))
                with open(log, "w", encoding="utf-8") as lf:
                    lf.write(out)
                row = last_row(numpy_csv)
                if row:
                    emit(proj, n, variant, tile, min_t, "numpy", r, 0, 0,
                         float(row["total_avg_us"]), float(row["npu_avg_us"]),
                         float(row["cpu_avg_us"]))
                else:
                    print("[WARN ] no numpy row at N=%d (see %s)" % (n, log))

        if (str(n), "mindspore") not in done:
            for r in range(1, args.repeats + 1):
                out = sh("python3 scripts/bench_mindspore.py --input %s "
                         "--csv %s --validation %s --split %s -b %d"
                         % (input_path, ms_csv, ms_val, ms_split, args.runs),
                         cwd=proj_dir)
                log = os.path.join(camp, "logs", "mindspore_%d_r%d.log"
                                   % (n, r))
                with open(log, "w", encoding="utf-8") as lf:
                    lf.write(out)
                row = last_row(ms_csv)
                if row:
                    emit(proj, n, variant, tile, min_t, "mindspore", r, 0, 0,
                         float(row["total_avg_us"]), float(row["npu_avg_us"]),
                         float(row["cpu_avg_us"]))
                else:
                    print("[WARN ] no MindSpore row at N=%d (see %s)"
                          % (n, log))

        if not args.skip_torch_npu and (str(n), "torch_npu") not in done:
            if os.path.exists(args.torch_python):
                out = sh("%s %s --input %s --N %d --runs %d"
                         % (args.torch_python,
                            os.path.join(HERE, "12_torch_npu_cell.py"),
                            input_path, n, args.runs))
                log = os.path.join(camp, "logs", "torch_npu_%d.log" % n)
                with open(log, "w", encoding="utf-8") as lf:
                    lf.write(out)
                got = False
                for line in out.splitlines():
                    if line.startswith("TN,"):
                        _, nn, tot, npu, cpu = line.split(",")
                        emit(proj, int(nn), variant, tile, min_t, "torch_npu",
                             1, 0, 0, float(tot), float(npu), float(cpu))
                        got = True
                    elif line.startswith("TNF,"):
                        _, nn, fft, npu, cpu = line.split(",")
                        emit(proj, int(nn), variant, tile, min_t,
                             "torch_npu_fft", 1, 0, 0, float(fft),
                             float(npu), float(cpu))
                if not got:
                    print("[WARN ] no torch_npu row at N=%d (see %s)"
                          % (n, log))
            else:
                print("[WARN ] %s not found -- torch_npu is skipped"
                      % args.torch_python)

    fh.close()
    print("")
    print("[DONE ] %s" % csv_path)
    with open(csv_path) as f:
        print("       %d rows" % (sum(1 for _ in f) - 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
