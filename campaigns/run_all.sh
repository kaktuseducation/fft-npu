#!/usr/bin/env bash
# run_all.sh -- the campaigns in the order they depend on each other.
#
#   bash run_all.sh prepare
#   bash run_all.sh headline
#   bash run_all.sh matrix
#   bash run_all.sh host
#   bash run_all.sh torch
#   bash run_all.sh alt
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "${1:-help}" in
    prepare)  bash "$HERE/00_prepare.sh" ;;
    headline) bash "$HERE/10_headline.sh" && python3 "$HERE/11_headline_report.py" ;;
    matrix)   python3 "$HERE/20_matrix_repeat.py" --procs 2 --runs 3 ;;
    report)   python3 "$HERE/21_matrix_report.py" --project OddFFT ;;
    host)     python3 "$HERE/30_host_libs.py" ;;
    torch)    python3 "$HERE/40_torch_npu.py" ;;
    alt)      bash "$HERE/50_alt_modes.sh" ;;
    *)        echo "usage: bash run_all.sh {prepare|headline|matrix|report|host|torch|alt}" ;;
esac
