#!/bin/bash
# Installs the MindSpore (vendor NPU) baseline into an existing project tree
# and wires it into run_matrix.sh next to the NumPy baseline.
#
#   bash install_npu_baseline.sh /path/to/Power2
#   bash install_npu_baseline.sh /path/to/OddFFT
#
# What it does, and nothing else:
#   1. copies scripts/bench_mindspore.py, scripts/make_comparison.py and
#      scripts/roofline.py into the tree
#   2. adds one bench_mindspore.py call to run_matrix.sh, immediately after the
#      bench_numpy.py call, so one sweep collects both baselines
#   3. adds mindspore_baseline to the list of CSVs that run_matrix.sh rotates
#      on a fresh run, so a restarted sweep does not mix two sessions' rows
#
# It backs up run_matrix.sh before touching it and refuses to patch twice.

set -eu

TARGET="${1:-}"
if [ -z "$TARGET" ]; then
    echo "usage: bash install_npu_baseline.sh /path/to/project"
    exit 1
fi
if [ ! -d "$TARGET/scripts" ] || [ ! -f "$TARGET/run_matrix.sh" ]; then
    echo "[ERROR] $TARGET does not look like one of the project trees"
    echo "        (expected scripts/ and run_matrix.sh inside it)"
    exit 1
fi

HERE=$(cd "$(dirname "${BASH_SOURCE:-$0}")" && pwd)

for f in bench_mindspore.py make_comparison.py roofline.py; do
    if [ ! -f "$HERE/$f" ]; then
        echo "[ERROR] $HERE/$f is missing"
        exit 1
    fi
    cp "$HERE/$f" "$TARGET/scripts/$f"
    chmod +x "$TARGET/scripts/$f"
    echo "[OK   ] scripts/$f"
done

RM="$TARGET/run_matrix.sh"

if grep -q "bench_mindspore.py" "$RM"; then
    echo "[SKIP ] run_matrix.sh already calls bench_mindspore.py"
else
    cp "$RM" "$RM.bak_before_npu_baseline"
    echo "[OK   ] backed up run_matrix.sh -> run_matrix.sh.bak_before_npu_baseline"

    # The NumPy call is a two-line statement (the command plus its continued
    # redirect), so the insertion goes after the line carrying the redirect.
    python3 - "$RM" <<'PYEOF'
import re
import sys

path = sys.argv[1]
with open(path) as f:
    lines = f.readlines()

out = []
inserted = False
i = 0
while i < len(lines):
    out.append(lines[i])
    if not inserted and "bench_numpy.py" in lines[i]:
        # Consume the continuation lines of the numpy invocation so the new
        # call lands after the whole statement, not inside it.
        j = i
        while out[-1].rstrip().endswith("\\") and j + 1 < len(lines):
            j += 1
            out.append(lines[j])
        indent = re.match(r"[ \t]*", lines[i]).group(0)
        out.append(
            f'{indent}# The vendor NPU baseline: the same transform, on the same\n'
            f'{indent}# device, through MindSpore. This is the comparison that holds\n'
            f'{indent}# the hardware fixed, so it is the one that isolates what these\n'
            f'{indent}# kernels contribute. A missing MindSpore is not fatal to the\n'
            f'{indent}# sweep -- the cell simply goes unmeasured and says so.\n'
            f'{indent}python3 scripts/bench_mindspore.py --input ./input/input_x.bin \\\n'
            f'{indent}        --csv ./output/mindspore_baseline.csv \\\n'
            f'{indent}        > ./logs/mindspore_N${{N}}.log 2>&1 \\\n'
            f'{indent}    || echo "[WARN] MindSpore baseline failed at N=$N -- see logs/mindspore_N${{N}}.log"\n'
        )
        inserted = True
        i = j
    i += 1

if not inserted:
    sys.stderr.write("[ERROR] no bench_numpy.py call found in run_matrix.sh; "
                     "patch not applied\n")
    sys.exit(2)

with open(path, "w") as f:
    f.writelines(out)
print("[OK   ] run_matrix.sh now collects the MindSpore baseline too")
PYEOF

    # Rotate the new CSV alongside the others on a fresh run.
    if grep -q 'for _csv in matrix results numpy_baseline validation' "$RM"; then
        sed -i 's/for _csv in matrix results numpy_baseline validation/for _csv in matrix results numpy_baseline mindspore_baseline mindspore_split_all_runs validation/' "$RM"
        echo "[OK   ] fresh-run rotation now covers mindspore_baseline"
    else
        echo "[WARN ] could not find the CSV rotation loop; mindspore_baseline.csv"
        echo "        will accumulate across sweeps. Harmless for correctness --"
        echo "        make_comparison.py aggregates every run it finds -- but"
        echo "        move it aside by hand if you want one session per file."
    fi
fi

echo ""
echo "Done. Next:"
echo "  cd $TARGET"
echo "  python3 scripts/gen_data.py -N 4096"
echo "  python3 scripts/bench_mindspore.py            # check it runs at all"
echo "  bash run_matrix.sh                            # full sweep, both baselines"
echo "  python3 scripts/make_comparison.py --figure"
echo "  python3 scripts/roofline.py --baselines output/numpy_baseline.csv output/mindspore_baseline.csv"
