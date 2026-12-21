#!/bin/bash
# sip_baselines.sh — same shape as sweep_baselines.sh, for the SiP baseline.
# Needs setup_sip.sh to have been run first (so scripts/bench_sip exists and
# ASDSIP_HOME_PATH / ASCEND_HOME_PATH are set in the current shell).
#
#   bash sip_baselines.sh ./FFTBench "64 4096 262144"
#   bash sip_baselines.sh ./OddFFT   "125 243 256 343 720 2187 2401 3125 3600 4096 15625 16807 19683 30240 32768 65536 100800"
set -u
PROJ="${1:?usage: bash sip_baselines.sh <project-dir> <N list>}"
shift
NLIST="$*"
cd "$PROJ" || exit 1
mkdir -p logs output

if [ ! -x ./scripts/bench_sip ]; then
    echo "[ERROR] ./scripts/bench_sip not found/executable — run setup_sip.sh first."
    exit 1
fi

echo "[INFO] project: $PROJ"
echo "[INFO] lengths: $NLIST"
for N in $NLIST; do
    printf "[N=%-8s] gen ... " "$N"
    python3 scripts/gen_data.py -N "$N" > /dev/null 2>&1 || { echo "gen FAILED"; continue; }
    printf "sip ... "
    ./scripts/bench_sip --input ./input/input_x.bin --golden ./output/golden.bin \
        --warmup 5 --runs 20 --device-id 0 \
        --csv ./output/sip_baseline.csv \
        --split ./output/sip_split_all_runs.csv \
        --validation ./output/validation.csv \
        > ./logs/sip_N${N}.log 2>&1 \
        && echo "ok" || echo "FAIL (see logs/sip_N${N}.log)"
done
echo "[DONE] $PROJ"
