#!/usr/bin/env bash
# 50_alt_modes.sh -- the repeat campaign with the two host binding modes
# ALTERNATED instead of run one after the other.
#
# WHY. In the first campaign the unbound configuration was measured first for
# every cell and the bound one second. The two are therefore confounded with
# the order of measurement: a systematic penalty on whichever mode comes
# first cannot be told apart from an effect of the mode itself. The campaign
# showed the bound mode faster by 9-20% in the host-heavy cells, so the
# confound is not hypothetical.
#
# WHAT THIS DOES. The same seventeen cells, the same thirty runs each, but the
# order of the two modes is reversed in every second process. If the mode
# effect survives, it is a property of the mode; if it disappears, it was the
# order.
#
#   bash 50_alt_modes.sh                # 10 processes x 3 runs per mode
#   PROCS=10 RUNS=3 bash 50_alt_modes.sh
#
# Output: campaign/alt/alt_campaign.csv
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/.." && pwd)}
PROCS=${PROCS:-10}
RUNS=${RUNS:-3}
CAMPDIR=${CAMPDIR:-$ROOT/campaign/alt}
CSV=$CAMPDIR/alt_campaign.csv
mkdir -p "$CAMPDIR/logs"

if [ -n "${ASCEND_INSTALL_PATH:-}" ]; then A=$ASCEND_INSTALL_PATH
elif [ -n "${ASCEND_HOME_PATH:-}" ]; then A=$ASCEND_HOME_PATH
elif [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then A=$HOME/Ascend/ascend-toolkit/latest
else A=/usr/local/Ascend/ascend-toolkit/latest; fi
if [ -f "$A/bin/setenv.bash" ]; then
    ( set +u; source "$A/bin/setenv.bash" >/dev/null 2>&1 )
else
    echo "[ERROR] $A/bin/setenv.bash not found"
    exit 1
fi

if [ ! -s "$CSV" ]; then
    echo "project,variant,N,tile,min_t,binding,mode_order,process,run,total_us,npu_us,cpu_us" > "$CSV"
fi

# project | variant | N | tile | floor
CELLS="
OddFFT|blu/bluestein_r4_psm_xs|3600|352|8
OddFFT|mix/frank_hi_psm_xs|100800|352|8
OddFFT|mix/frank_hi_psm_xs|100800|64|8
OddFFT|mix/frank_hi_psm_xs|100800|8|8
OddFFT|mix/frank_hi_psm_xs|100800|352|64
OddFFT|mix/frank_hi_psm_xs|100800|352|1
OddFFT|mix/frank_lo_psm_xs|100800|352|8
OddFFT|r4/direct_ps_xs|4096|8|8
OddFFT|r4/direct_psm_xs|4096|8|8
OddFFT|r7/direct_psm_xs|2401|352|8
OddFFT|r7/rader_psm_xs|2401|352|8
OddFFT|r7/sym_psm_xs|2401|352|8
OddFFT|r7/winograd_psm_xs|2401|352|8
FFTBench|r4/dit_fs_xs|4096|8|0
FFTBench|r4/dit_fs_xs|262144|8|0
FFTBench|r4/dit_fsm_xs|4096|8|0
FFTBench|r4/dit_fsm_xs|262144|8|0
"

# The OpenMP state is part of the protocol, not a detail of the shell.
# The matrix runner sets the thread count from the cgroup quota and the
# placement by calibration; without the thread count the OpenMP runtime lays
# nproc threads on a quarter of that quota, and the cells with a host stage
# measure several times slower than they do under the matrix protocol.
if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r _Q _P < /sys/fs/cgroup/cpu.max
    if [ "$_Q" != "max" ]; then OMP_THREADS=$(( _Q / _P )); fi
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
    _Q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
    _P=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
    if [ "$_Q" -gt 0 ] 2>/dev/null; then OMP_THREADS=$(( _Q / _P )); fi
fi
if [ -z "${OMP_THREADS:-}" ] || [ "$OMP_THREADS" -lt 1 ] 2>/dev/null; then
    OMP_THREADS=$(nproc)
fi
export OMP_NUM_THREADS="$OMP_THREADS"
echo "[INFO ] OpenMP threads: $OMP_THREADS"

LAST=""
while IFS='|' read -r PROJ V N T MT; do
    [ -z "$PROJ" ] && continue
    if [ "$PROJ$T$MT" != "$LAST" ]; then
        cd "$ROOT/$PROJ" || exit 1
        export LD_LIBRARY_PATH="$(pwd)/build/lib:${LD_LIBRARY_PATH:-}"
        if [ "$PROJ" = "OddFFT" ]; then
            python3 scripts/gen_data.py -N "$N" --any --input-dir ./input --output-dir ./output > /dev/null 2>&1
            BIN=./build/oddfft
        else
            python3 scripts/gen_data.py -N "$N" --input-dir ./input --output-dir ./output > /dev/null 2>&1
            BIN=./build/ascendc_kernels_bbit
        fi
        LAST="$PROJ$T$MT"
    fi

    for P in $(seq 1 "$PROCS"); do
        # odd processes: unbound first; even processes: bound first
        if [ $((P % 2)) -eq 1 ]; then
            ORDER="unbound bound"
        else
            ORDER="bound unbound"
        fi
        for MODE in $ORDER; do
            if [ "$MODE" = "bound" ]; then
                export OMP_PROC_BIND=close
                export OMP_PLACES=cores
            else
                export OMP_PROC_BIND=false
                unset OMP_PLACES
            fi
            export OMP_NUM_THREADS="$OMP_THREADS"
            LOG="$CAMPDIR/logs/alt_${PROJ}_${N}_${MODE}_p${P}.log"
            if [ "$PROJ" = "OddFFT" ]; then
                timeout 600 "$BIN" "$V" "$T" 2 "$RUNS" "$MT" > "$LOG" 2>&1
            else
                timeout 600 "$BIN" "$V" "$T" 2 "$RUNS" > "$LOG" 2>&1
            fi
            awk -v proj="$PROJ" -v v="$V" -v n="$N" -v t="$T" -v mt="$MT" \
                -v mode="$MODE" -v order="$ORDER" -v p="$P" '
                /\[RUN/ {
                    run=""; npu=""; cpu=""; tot="";
                    for (i = 1; i <= NF; i++) {
                        f = $i
                        if (f ~ /^[0-9]+\/[0-9]+$/) { run = $i; sub(/\/.*/, "", run); continue }
                        if (f == "npu_us=")   { npu = $(i+1); i++; continue }
                        if (f == "cpu_us=")   { cpu = $(i+1); i++; continue }
                        if (f == "total_us=") { tot = $(i+1); i++; continue }
                        if (f ~ /^npu_us=/)   { npu = substr(f, 8);  gsub(/ /, "", npu); continue }
                        if (f ~ /^cpu_us=/)   { cpu = substr(f, 8);  gsub(/ /, "", cpu); continue }
                        if (f ~ /^total_us=/) { tot = substr(f, 10); gsub(/ /, "", tot); continue }
                    }
                    if (tot != "") print proj "," v "," n "," t "," mt "," mode "," order "," p "," run "," tot "," npu "," cpu
                }' "$LOG" >> "$CSV"
        done
    done
    echo "[CELL] $PROJ $V N=$N tile=$T floor=$MT  ($PROCS processes x $RUNS runs x 2 modes)"
done <<< "$CELLS"

echo ""
echo "[DONE ] $CSV"
wc -l "$CSV"
