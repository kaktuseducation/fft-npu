#!/usr/bin/env bash
# 00_prepare.sh -- what the campaigns need before they can run.
#
# Checks, without changing anything: the CANN environment, the built binaries,
# the canonical matrices, and the host FFT libraries. Everything that is
# missing is reported with the command that fixes it.
#
#   bash 00_prepare.sh            # report only
#   bash 00_prepare.sh --install  # also try to install the host FFT libraries
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

echo "=============================================================="
echo "0. CANN environment"
echo "=============================================================="
if [ -n "${ASCEND_INSTALL_PATH:-}" ]; then A=$ASCEND_INSTALL_PATH
elif [ -n "${ASCEND_HOME_PATH:-}" ]; then A=$ASCEND_HOME_PATH
elif [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then A=$HOME/Ascend/ascend-toolkit/latest
else A=/usr/local/Ascend/ascend-toolkit/latest; fi
echo "toolkit path: $A"
if [ -f "$A/bin/setenv.bash" ]; then
    echo "setenv.bash : present"
    ( set +u; source "$A/bin/setenv.bash" >/dev/null 2>&1 )
    echo "cann version: $(cat $A/version.cfg 2>/dev/null | head -3 | tr '\n' ' ')"
else
    echo "setenv.bash : MISSING -- the kernels cannot be run without it"
fi

echo ""
echo "=============================================================="
echo "1. binaries"
echo "=============================================================="
for p in FFTBench OddFFT; do
    case $p in
        FFTBench) B=./build/ascendc_kernels_bbit ;;
        OddFFT)   B=./build/oddfft ;;
    esac
    if [ -x "$p/$B" ]; then echo "$p: $B present"
    else echo "$p: $B MISSING -- run: cd $p && bash run_matrix.sh (or cmake --build build)"; fi
done

echo ""
echo "=============================================================="
echo "2. canonical matrices"
echo "=============================================================="
for p in FFTBench OddFFT; do
    for f in output/matrix_final.csv output/matrix.csv; do
        if [ -s "$p/$f" ]; then
            rows=$(($(wc -l < "$p/$f") - 1))
            echo "$p/$f : $rows rows"
        fi
    done
    ls "$p"/output/matrix.csv.bak_* 2>/dev/null | while read -r b; do
        echo "   backup: $b ($(( $(wc -l < "$b") - 1 )) rows)"
    done
done
if [ ! -s FFTBench/output/matrix_final.csv ]; then
    echo ""
    echo "FFTBench/output/matrix_final.csv is MISSING. If a rotated backup exists,"
    echo "the canonical table is that backup:"
    echo "    cp FFTBench/output/matrix.csv.bak_* FFTBench/output/matrix_final.csv"
fi

echo ""
echo "=============================================================="
echo "3. host FFT libraries (for campaign 30)"
echo "=============================================================="
if ldconfig -p 2>/dev/null | grep -q libfftw3; then
    echo "FFTW3 : present"
else
    echo "FFTW3 : missing -- install with:  sudo apt-get install -y libfftw3-dev"
fi
python3 - <<'PY'
import importlib.util
print("oneMKL (mkl_fft) :", "present" if importlib.util.find_spec("mkl_fft") else
      "missing -- install with:  pip install mkl mkl_fft")
try:
    import torch, importlib.util
    print("torch :", torch.__version__,
          "| torch_npu:", "present" if importlib.util.find_spec("torch_npu") else "missing")
except Exception as e:
    print("torch : missing --", e)
PY

echo ""
echo "=============================================================="
echo "4. what the campaigns will write"
echo "=============================================================="
echo "  campaign/headline/headline_campaign.csv   campaign 10 (the headline table)"
echo "  campaign/matrix/matrix_repeat.csv         campaign 20 (every matrix cell)"
echo "  campaign/host/host_libs.csv               campaign 30 (NumPy / FFTW / MKL)"
echo "  campaign/torch_npu/torch_npu_probe.json   campaign 40 (the torch_npu path)"
echo "  campaign/alt/                             campaign 50 (alternating binding)"
