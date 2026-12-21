#!/usr/bin/env bash
# repeat_campaign.sh — re-measure the cells the dissertation's conclusions
# rest on, with repeats, under two OpenMP policies.
#
# Usage:  bash repeat_campaign.sh <project-dir> [processes-per-cell] [runs-per-process]
#   project-dir:  ./OddFFT   or   ./FFTBench
#
# WHAT IT DOES, AND WHY IT IS SHAPED THIS WAY.
#
# The pre-review asked for repeated measurements and an uncertainty estimate
# on the key conclusions. The matrix already records, for every cell, the
# mean of the repeats the binary ran plus the fastest and the slowest of
# them — so the within-cell spread is known. What is NOT known is how much
# of the spread comes from the OpenMP threads migrating across a
# quota-limited CPU set, and how stable a verdict is when the cells are
# re-measured instead of taken once.
#
# So each target cell is measured twice:
#
#   unbound : OMP_PROC_BIND=false, OMP_PLACES unset — the configuration the
#             matrix was collected under.
#   bound   : OMP_PROC_BIND=close, OMP_PLACES=cores — the configuration the
#             project's own notes record as 1.55x faster with a coefficient
#             of variation of 2.8% against 15.6%.
#
# and, in each configuration, in PROCESSES separate processes with RUNS timed
# runs inside each process, so that the between-process spread and the
# within-process spread can be told apart.
#
# Every timed run becomes one row of output/repeat_campaign.csv:
#     project,variant,N,tile,min_t,binding,process,run,total_us,npu_us,cpu_us,rc
#
# The output/ directory is backed up before the campaign and restored after
# it: the binary appends its rows to output/matrix.csv, and an archive that
# a campaign run has polluted is worse than no archive.

set -u

PROJ="${1:-./OddFFT}"
PROCESSES="${2:-10}"
RUNS="${3:-3}"

if [ ! -d "$PROJ" ]; then
    echo "[ERROR] no such project directory: $PROJ"
    exit 1
fi
cd "$PROJ"
PROJ_DIR=$(pwd)
PROJ_NAME=$(basename "$PROJ_DIR")

# ---------------------------------------------------------------- CANN env
if [ -n "${ASCEND_INSTALL_PATH:-}" ]; then
    _ASCEND=$ASCEND_INSTALL_PATH
elif [ -n "${ASCEND_HOME_PATH:-}" ]; then
    _ASCEND=$ASCEND_HOME_PATH
elif [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
    _ASCEND=$HOME/Ascend/ascend-toolkit/latest
else
    _ASCEND=/usr/local/Ascend/ascend-toolkit/latest
fi
if [ ! -f "$_ASCEND/bin/setenv.bash" ]; then
    echo "[ERROR] $_ASCEND/bin/setenv.bash not found — is the toolkit installed?"
    exit 1
fi
# shellcheck disable=SC1091
source "$_ASCEND/bin/setenv.bash"
echo "[INFO] CANN environment sourced from $_ASCEND"

# --------------------------------------------------------------- build
if [ "$PROJ_NAME" = "OddFFT" ]; then
    BIN=./build/oddfft
else
    BIN=./build/ascendc_kernels_bbit
fi
echo "[INFO] building $BIN"
rm -rf build
cmake -B build -DRUN_MODE=npu -DSOC_VERSION=Ascend910B4 \
      -DASCEND_CANN_PACKAGE_PATH="$_ASCEND" > /dev/null
cmake --build build -j > /dev/null || { echo "[ERROR] the build failed"; exit 1; }
export LD_LIBRARY_PATH="$PROJ_DIR/build/lib:${LD_LIBRARY_PATH:-}"

# ------------------------------------------------------- OpenMP settings
OMP_THREADS=""
if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r _q _p < /sys/fs/cgroup/cpu.max
    [ "$_q" != "max" ] && OMP_THREADS=$(( _q / _p ))
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    _q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
    _p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    [ "$_q" -gt 0 ] && OMP_THREADS=$(( _q / _p ))
fi
if [ -z "$OMP_THREADS" ] || [ "$OMP_THREADS" -lt 1 ]; then OMP_THREADS=$(nproc); fi
export OMP_NUM_THREADS="$OMP_THREADS"
echo "[INFO] OMP_NUM_THREADS=$OMP_THREADS (nproc=$(nproc))"

# ------------------------------------------------------------- the cells
# "variant N tile min_t" — the cells the conclusions rest on.
if [ "$PROJ_NAME" = "OddFFT" ]; then
    CELLS=(
        "mix/frank_hi_psm_xs 100800 352 8"
        "mix/frank_lo_psm_xs 100800 352 8"
        "mix/frank_hi_psm_xs 100800 64 8"
        "mix/frank_hi_psm_xs 100800 8 8"
        "mix/frank_hi_psm_xs 100800 352 64"
        "mix/frank_hi_psm_xs 100800 352 1"
        "r7/sym_psm_xs 2401 352 8"
        "r7/winograd_psm_xs 2401 352 8"
        "r7/direct_psm_xs 2401 352 8"
        "r7/rader_psm_xs 2401 352 8"
        "r4/direct_ps_xs 4096 8 8"
        "r4/direct_psm_xs 4096 8 8"
        "blu/bluestein_r4_psm_xs 3600 352 8"
    )
else
    CELLS=(
        "r4/dit_fsm_xs 262144 8 8"
        "r4/dit_fs_xs 262144 8 8"
        "r4/dit_fsm_xs 4096 8 8"
        "r4/dit_fs_xs 4096 8 8"
    )
fi

# ------------------------------------------------------- backup output/
BAK=./.campaign_backup_output
rm -rf "$BAK"
cp -r ./output "$BAK" 2>/dev/null || mkdir -p "$BAK"
CAMPDIR=./campaign
rm -rf "$CAMPDIR"
mkdir -p "$CAMPDIR/logs"
CSV=$CAMPDIR/repeat_campaign.csv
echo "project,variant,N,tile,min_t,binding,process,run,total_us,npu_us,cpu_us,rc" > "$CSV"

restore() {
    echo "[INFO] restoring output/ from the backup"
    rm -rf ./output
    cp -r "$BAK" ./output
    rm -rf "$BAK"
}
trap restore EXIT

LAST_N=""
for cell in "${CELLS[@]}"; do
    set -- $cell
    V="$1"; N="$2"; T="$3"; MT="${4:-8}"
    if [ "$PROJ_NAME" != "OddFFT" ]; then MT=""; fi

    if [ "$N" != "$LAST_N" ]; then
        rm -f ./input/input_x.bin ./output/golden.bin
        if [ "$PROJ_NAME" = "OddFFT" ]; then
            python3 scripts/gen_data.py -N "$N" --any --input-dir ./input \
                    --output-dir ./output > /dev/null 2>&1 \
                || { echo "[ERROR] gen_data failed for N=$N"; continue; }
        else
            python3 scripts/gen_data.py -N "$N" --input-dir ./input \
                    --output-dir ./output > /dev/null 2>&1 \
                || { echo "[ERROR] gen_data failed for N=$N"; continue; }
        fi
        LAST_N="$N"
    fi

    for MODE in unbound bound; do
        if [ "$MODE" = "bound" ]; then
            export OMP_PROC_BIND=close
            export OMP_PLACES=cores
        else
            export OMP_PROC_BIND=false
            unset OMP_PLACES
        fi
        printf "[CELL ] %-26s N=%-7s tile=%-4s minT=%-3s %-8s " \
               "$V" "$N" "$T" "${MT:--}" "$MODE"
        ok=0
        for p in $(seq 1 "$PROCESSES"); do
            LOG="$CAMPDIR/logs/campaign_${V//\//_}_N${N}_t${T}_m${MT}_${MODE}_p${p}.log"
            if [ "$PROJ_NAME" = "OddFFT" ]; then
                timeout 600 "$BIN" "$V" "$T" 2 "$RUNS" "$MT" > "$LOG" 2>&1
            else
                timeout 600 "$BIN" "$V" "$T" 2 "$RUNS" > "$LOG" 2>&1
            fi
            rc=$?
            awk -v var="$V" -v n="$N" -v t="$T" -v mt="${MT:-0}" -v mode="$MODE" \
                -v p="$p" -v rc="$rc" -v proj="$PROJ_NAME" '
                /\[RUN/ {
                    run=""; npu=""; cpu=""; tot="";
                    for (i = 1; i <= NF; i++) {
                        f = $i
                        if (f ~ /^[0-9]+\/[0-9]+$/) { run = f; sub(/\/.*/, "", run); continue }
                        if (f == "npu_us=")   { npu = $(i+1); i++; continue }
                        if (f == "cpu_us=")   { cpu = $(i+1); i++; continue }
                        if (f == "total_us=") { tot = $(i+1); i++; continue }
                        if (f ~ /^npu_us=/)   { npu = substr(f, 8);  gsub(/ /, "", npu); continue }
                        if (f ~ /^cpu_us=/)   { cpu = substr(f, 8);  gsub(/ /, "", cpu); continue }
                        if (f ~ /^total_us=/) { tot = substr(f, 10); gsub(/ /, "", tot); continue }
                    }
                    if (tot != "") print proj "," var "," n "," t "," mt "," mode "," p "," run "," tot "," npu "," cpu "," rc
                }' "$LOG" >> "$CSV"
            [ "$rc" = "0" ] && ok=$((ok+1))
        done
        echo "$ok/$PROCESSES processes passed verification"
    done
done

echo ""
echo "[DONE ] the campaign is in $CSV"
echo "        next: python3 ../repeat_summary.py --campaign ./output/repeat_campaign.csv"

