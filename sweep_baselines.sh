#!/bin/bash
# Baseline-only sweep: the kernels are already measured, so this fills in just
# the two baseline rows at every length, on the same machine in the same
# session -- which is what makes them comparable with each other.
#
#   bash sweep_baselines.sh ./FFTBench "64 4096 262144"
#   bash sweep_baselines.sh ./OddFFT   "125 243 256 343 720 2187 2401 3125 3600 4096 15625 16807 19683 30240 32768 65536 100800"
#
# OddFFT's generator rejects an N that does not factor over {2,3,5,7}; for the
# prime and 11-smooth lengths pass --any to it (see README, "Reproducing").
set -u
PROJ="${1:?usage: bash sweep_baselines.sh <project-dir> <N list>}"
shift
NLIST="$*"
cd "$PROJ" || exit 1
mkdir -p logs output
echo "[INFO] project: $PROJ"
echo "[INFO] lengths: $NLIST"
for N in $NLIST; do
    printf "[N=%-8s] gen ... " "$N"
    python3 scripts/gen_data.py -N "$N" > /dev/null 2>&1 || { echo "gen FAILED"; continue; }
    printf "numpy ... "
    python3 scripts/bench_numpy.py --input ./input/input_x.bin \
        --csv ./output/numpy_baseline.csv > ./logs/numpy_N${N}.log 2>&1 \
        && printf "ok  " || printf "FAIL "
    printf "mindspore ... "
    python3 scripts/bench_mindspore.py --input ./input/input_x.bin \
        --csv ./output/mindspore_baseline.csv -b 10 \
        > ./logs/mindspore_N${N}.log 2>&1 \
        && echo "ok" || echo "FAIL (see logs/mindspore_N${N}.log)"
done
echo "[DONE] $PROJ"
