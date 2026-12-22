#!/usr/bin/env bash
# 01_mindspore_env.sh -- install MindSpore (Ascend build) in a separate conda env.
#
# WHY. Campaign 10 measures the vendor baseline (MindSpore) on the same input,
# in the same session, as the custom kernels and NumPy. The MindSpore Ascend
# wheels are not part of the PyTorch environment of the instance, and mixing
# them into it risks changing numpy underneath torch. So MindSpore gets its
# own environment, and campaign 10 is run from inside that environment.
#
# Requirements (from the MindSpore Ascend install guide): CANN 9.0.x-9.2.x
# (this instance: 9.1.0), Linux-aarch64, Python 3.10-3.12, GCC 9.5-11.3.
#
#   bash 01_mindspore_env.sh                    # create the env and install
#   MS_VERSION=2.10.0 bash 01_mindspore_env.sh  # older wheel
#   PY_VER=3.12 bash 01_mindspore_env.sh        # match the torch env
#
# After it succeeds:
#   conda activate ms
#   REPEATS=3 RUNS=10 PROCS=3 bash campaigns/10_headline.sh
set -u
MS_VERSION=${MS_VERSION:-2.11.0}
ENV_NAME=${ENV_NAME:-ms}
PY_VER=${PY_VER:-3.11}
REPO=https://repo.mindspore.cn/pypi/simple

echo "[INFO ] MindSpore version: $MS_VERSION | env: $ENV_NAME | python: $PY_VER"

echo ""
echo "== host toolchain =="
if ! command -v gcc >/dev/null 2>&1; then
    echo "[WARN ] gcc is not installed -- try: sudo yum install -y gcc"
else
    gcc --version | head -1
fi

CONDA_BASE=$(conda info --base)
if conda env list | grep -qE "^$ENV_NAME[[:space:]]"; then
    echo "[INFO ] env $ENV_NAME already exists -- reusing it"
else
    conda create -n "$ENV_NAME" "python=$PY_VER" -y
fi
MSPY="$CONDA_BASE/envs/$ENV_NAME/bin/python"
if [ ! -x "$MSPY" ]; then
    echo "[ERROR ] $MSPY not found -- conda create failed?"
    exit 1
fi

"$MSPY" -m pip install -U pip -q

echo ""
echo "== numpy is pinned to 1.x =="
# The TVM inside the CANN 'te' package is built against the numpy 1.x C API.
# Under numpy 2 it fails to import -- MindSpore then reports
# "partially initialized module 'tvm' has no attribute '_ffi' (circular import)"
# and every op fails with "Initialize GE failed!".  1.26.4 is also the version
# in the torch environment, so the NumPy baseline of the campaign stays
# comparable with the one quoted in Chapter 6.
"$MSPY" -m pip install "numpy==1.26.4"

echo ""
echo "== the dependencies the CANN 'te' package needs =="
# Without them the import of 'te' fails and MindSpore reports
# "No module named 'decorator'".
"$MSPY" -m pip install attrs decorator sympy jinja2 cloudpickle ml-dtypes

echo ""
echo "== installing mindspore $MS_VERSION into $ENV_NAME =="
"$MSPY" -m pip install "mindspore==$MS_VERSION" -i "$REPO" --trusted-host repo.mindspore.cn \
    --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
rc=$?
if [ $rc -ne 0 ]; then
    echo "[WARN ] mindspore $MS_VERSION did not install (rc=$rc) -- trying 2.10.0"
    "$MSPY" -m pip install "mindspore==2.10.0" -i "$REPO" --trusted-host repo.mindspore.cn \
        --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple
fi

echo ""
echo "== verification =="
"$MSPY" - <<'PYEOF'
import numpy as np
import mindspore as ms
print("[INFO ] numpy", np.__version__, "| mindspore", ms.__version__)
ms.set_context(device_target="Ascend", device_id=0)
x = ms.Tensor(np.ones(64, dtype=np.complex64))
y = ms.ops.fft(x)
print("[OK   ] Ascend context OK, ops.fft on a 64-point tensor returned", y.shape)
PYEOF
rc=$?
if [ $rc -eq 0 ]; then
    echo ""
    echo "[DONE ] run campaign 10 from inside this env:"
    echo "        conda activate $ENV_NAME"
    echo "        REPEATS=3 RUNS=10 PROCS=3 bash campaigns/10_headline.sh"
else
    echo ""
    echo "[FAIL ] MindSpore is not usable here. If the error is still about"
    echo "       the 'tvm' import, rebuild the env on the same Python as the"
    echo "       torch environment:  PY_VER=3.12 bash 01_mindspore_env.sh"
    echo "       (ENV_NAME=ms312 to keep both side by side)."
    echo "       If the network blocks repo.mindspore.cn, skip the vendor"
    echo "       column: campaign 10 still compares the kernels against NumPy"
    echo "       under one matched protocol, and the MindSpore column of"
    echo "       Chapter 6 is left untouched -- stated as a limitation."
fi
exit $rc
