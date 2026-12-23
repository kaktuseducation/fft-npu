#!/usr/bin/env python3
"""Campaign 20 -- re-measure EVERY cell of the canonical matrix.

The thesis promises, in Section 6.9, a per-cell uncertainty estimate for the
whole matrix, and states that the 1188 verified cells currently carry none.
This is that measurement: every PASSing cell of the canonical matrix is run
again, several times, in several processes, and every timed run is written
down.

    python3 20_matrix_repeat.py --procs 2 --runs 3
    python3 20_matrix_repeat.py --project OddFFT --limit 50   # a slice first

The run is resumable: cells already present in the CSV are skipped, so the
script can be stopped and started again.

Output: campaign/matrix/matrix_repeat.csv
Report: python3 21_matrix_report.py
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

KEY_COLUMNS = ["project", "impl", "variant", "radix", "butterfly", "scheme",
               "granularity", "layout", "unit", "terms", "mm", "N", "tile",
               "min_t", "cube_batch", "cores", "cpu_first"]
RUN_RE = re.compile(
    r"\[RUN[^\]]*\]\s*(\d+)/(\d+).*?npu_us=\s*([0-9.]+).*?"
    r"cpu_us=\s*([0-9.]+).*?total_us=\s*([0-9.]+)")


def find_root(start):
    cur = os.path.abspath(start)
    for _ in range(5):
        if os.path.isdir(os.path.join(cur, "OddFFT")) and \
           os.path.isdir(os.path.join(cur, "FFTBench")):
            return cur
        cur = os.path.dirname(cur)
    return os.path.abspath(start)


def cgroup_threads():
    """The thread count the container is allowed, the way run_matrix.sh reads it.

    Without this the OpenMP runtime takes nproc, which on this instance is the
    host's count, and lays that many threads on a quota of a quarter of it:
    the cells with a host stage then measure several times slower than the
    same cell measured under the matrix protocol, and the campaign measures
    the oversubscription instead of the cell.
    """
    for path, fmt in (("/sys/fs/cgroup/cpu.max", "v2"),
                      ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "v1")):
        try:
            if fmt == "v2":
                with open(path) as f:
                    quota, period = f.read().split()
                if quota == "max":
                    continue
                n = int(quota) // int(period)
            else:
                with open(path) as f:
                    quota = int(f.read().strip())
                with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                    period = int(f.read().strip())
                if quota <= 0:
                    continue
                n = quota // period
            if n >= 1:
                return n
        except (OSError, ValueError):
            continue
    return os.cpu_count() or 1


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


def matrix_path(proj_dir):
    for name in ("matrix_final.csv", "matrix.csv"):
        p = os.path.join(proj_dir, "output", name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def load_matrix(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if (r.get("status") or "").strip().upper() == "PASS"]


def cell_key(r, proj):
    return tuple((r.get(c) or "") for c in KEY_COLUMNS[1:]) + (proj,)


def run_binary(proj_dir, binary, variant, tile, runs, min_t, setenv):
    cmd = []
    if setenv:
        cmd.append("source %s >/dev/null 2>&1;" % setenv)
    cmd.append("export LD_LIBRARY_PATH=\"%s/build/lib:$LD_LIBRARY_PATH\";" % proj_dir)
    cmd.append("cd %s;" % proj_dir)
    if min_t is None:
        cmd.append("exec ./%s %s %s 2 %d" % (binary, variant, tile, runs))
    else:
        cmd.append("exec ./%s %s %s 2 %d %s" % (binary, variant, tile, runs, min_t))
    proc = subprocess.run(["bash", "-c", " ".join(cmd)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=900)
    return proc.stdout or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--procs", type=int, default=2, help="processes per cell")
    ap.add_argument("--runs", type=int, default=3, help="timed runs per process")
    ap.add_argument("--project", default="both", choices=["OddFFT", "FFTBench", "both"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N cells")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="OpenMP threads; 0 = read the cgroup quota, as the "
                         "matrix runner does")
    ap.add_argument("--omp-bind", default="false", choices=("false", "close"),
                    help="OpenMP placement for the whole campaign")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = find_root(args.root or os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "campaign", "matrix")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = args.out or os.path.join(out_dir, "matrix_repeat.csv")
    setenv = setenv_path()
    if not setenv:
        print("[ERROR] the CANN setenv.bash was not found -- cannot run the kernels")
        return 1
    print("[INFO ] CANN: %s" % setenv)

    # The OpenMP state is part of the protocol. The matrix runner sets it
    # explicitly (threads from the cgroup quota, placement calibrated per
    # machine); this campaign now does the same, so that the numbers it
    # produces are comparable with the table it is meant to describe.
    threads = args.omp_threads or cgroup_threads()
    os.environ["OMP_NUM_THREADS"] = str(threads)
    if args.omp_bind == "close":
        os.environ["OMP_PROC_BIND"] = "close"
        os.environ["OMP_PLACES"] = "cores"
    else:
        os.environ["OMP_PROC_BIND"] = "false"
        os.environ.pop("OMP_PLACES", None)
    print("[INFO ] OpenMP: threads=%d, OMP_PROC_BIND=%s, OMP_PLACES=%s"
          % (threads, args.omp_bind, os.environ.get("OMP_PLACES", "<unset>")))

    projects = ["OddFFT", "FFTBench"] if args.project == "both" else [args.project]
    binaries = {"OddFFT": "build/oddfft", "FFTBench": "build/ascendc_kernels_bbit"}

    header = KEY_COLUMNS + ["proc", "run", "cold", "total_us", "npu_us", "cpu_us"]
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # the same key the loop below builds -- cell_key() puts
                # the project last, so the tuples must be built the same way
                # here, otherwise nothing is ever recognised as done
                done.add((cell_key(r, r.get("project") or ""),
                          r.get("proc")))
        print("[INFO ] resuming: %d (cell, process) pairs already recorded" % len(done))
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=header).writeheader()

    fh = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=header)

    total_cells = 0
    for proj in projects:
        proj_dir = os.path.join(root, proj)
        mpath = matrix_path(proj_dir)
        if not mpath:
            print("[WARN ] no matrix for %s" % proj)
            continue
        rows = load_matrix(mpath)
        print("[INFO ] %s: %d PASSing cells in %s" % (proj, len(rows), mpath))
        by_n = {}
        for r in rows:
            by_n.setdefault(int(r["N"]), []).append(r)
        for n in sorted(by_n):
            if not by_n[n]:
                continue
            gen = ["python3", "scripts/gen_data.py", "-N", str(n)]
            if proj == "OddFFT":
                gen.append("--any")
            gen += ["--input-dir", "./input", "--output-dir", "./output"]
            g = subprocess.run(gen, cwd=proj_dir, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
            if g.returncode != 0:
                print("[WARN ] gen_data failed at %s N=%d" % (proj, n))
                continue
            for r in by_n[n]:
                total_cells += 1
                if args.limit and total_cells > args.limit:
                    print("[INFO ] limit reached")
                    fh.close()
                    return 0
                print("[CELL ] %d  %s N=%s %s/%s tile=%s"
                      % (total_cells, proj, n, r["impl"].strip(),
                         r["variant"].strip(), r["tile"].strip()))
                sys.stdout.flush()
                variant = "%s/%s" % (r["impl"].strip(), r["variant"].strip())
                tile = r["tile"].strip()
                min_t = r["min_t"].strip() if proj == "OddFFT" else None
                key = tuple(r.get(c, "") for c in KEY_COLUMNS[1:]) + (proj,)
                base = {c: r.get(c, "") for c in KEY_COLUMNS}
                base["project"] = proj
                for p in range(1, args.procs + 1):
                    if (key, str(p)) in done:
                        continue
                    out = run_binary(proj_dir, binaries[proj], variant, tile,
                                     args.runs, min_t, setenv)
                    log_dir = os.path.join(out_dir, "logs")
                    os.makedirs(log_dir, exist_ok=True)
                    log_path = os.path.join(
                        log_dir, "%s_N%s_%s_p%d.log" % (
                            proj, n, variant.replace("/", "_"), p))
                    with open(log_path, "w", encoding="utf-8") as lf:
                        lf.write(out)
                    found = 0
                    for m in RUN_RE.finditer(out):
                        run_no, _, npu, cpu, tot = m.groups()
                        row = dict(base)
                        row.update({"proc": p, "run": run_no,
                                    "cold": 1 if run_no == "1" else 0,
                                    "total_us": tot, "npu_us": npu, "cpu_us": cpu})
                        writer.writerow(row)
                        found += 1
                    if not found:
                        print("[WARN ] no [RUN] line for %s %s p%d (see %s)" %
                              (proj, variant, p, log_path))
                    fh.flush()
                    sys.stdout.flush()
                    # The pair (cell, process) counts as done only when this
                    # process has actually finished it. Marking the last
                    # process number for the whole cell would make the resume
                    # skip a process that never ran and repeat the one that
                    # did -- which is what happened in the first run.
                    done.add((key, str(p)))
    fh.close()
    print("")
    print("[DONE ] %s" % csv_path)
    print("       %d cells visited" % total_cells)
    return 0


if __name__ == "__main__":
    sys.exit(main())
