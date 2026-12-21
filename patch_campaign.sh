#!/usr/bin/env bash
# patch_campaign.sh — repair the two defects of repeat_campaign.sh in place.
#
#   bash patch_campaign.sh [path/to/repeat_campaign.sh]
#
# Two defects, both of which make the campaign produce nothing:
#
#   1. The campaign wrote its CSV and its logs into ./output/, and the script
#      restores ./output/ from a backup when it finishes — so the results
#      were deleted by the very step that protects the matrix. They now go
#      to ./campaign/, outside output/.
#
#   2. The per-run parser read the binary's line
#         [RUN   ] 1/30  npu_us=   1000.00  cpu_us=   2000.00  total_us=   3000.00
#      as if the value were glued to the key. It is not: the key and the
#      value are two whitespace-separated fields, so the parser found no
#      total and wrote nothing but the header. The new parser accepts both
#      forms.
#
set -u
TARGET="${1:-repeat_campaign.sh}"
if [ ! -f "$TARGET" ]; then
    echo "[ERROR] no such file: $TARGET"
    exit 1
fi

python3 - "$TARGET" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding='utf-8').read()
orig = s

# ---- 1. the artefacts must live outside output/ --------------------------
s = s.replace(
    'CSV=./output/repeat_campaign.csv',
    'CAMPDIR=./campaign\nrm -rf "$CAMPDIR"\nmkdir -p "$CAMPDIR/logs"\n'
    'CSV=$CAMPDIR/repeat_campaign.csv')
s = s.replace('LOG="./output/campaign_', 'LOG="$CAMPDIR/logs/campaign_')

# ---- 2. the per-run parser ----------------------------------------------
if 'awk -v var=' not in s:
    start = s.index('            awk -v')
    end = s.index('>> "$CSV"', start) + len('>> "$CSV"')
    new_awk = (
        '            awk -v var="$V" -v n="$N" -v t="$T" -v mt="${MT:-0}" '
        '-v mode="$MODE" \\\n'
        '                -v p="$p" -v rc="$rc" -v proj="$PROJ_NAME" \'\n'
        '                /\\[RUN/ {\n'
        '                    run=""; npu=""; cpu=""; tot="";\n'
        '                    for (i = 1; i <= NF; i++) {\n'
        '                        f = $i\n'
        '                        if (f ~ /^[0-9]+\\/[0-9]+$/) '
        '{ run = f; sub(/\\/.*/, "", run); continue }\n'
        '                        if (f == "npu_us=")   '
        '{ npu = $(i+1); i++; continue }\n'
        '                        if (f == "cpu_us=")   '
        '{ cpu = $(i+1); i++; continue }\n'
        '                        if (f == "total_us=") '
        '{ tot = $(i+1); i++; continue }\n'
        '                        if (f ~ /^npu_us=/)   '
        '{ npu = substr(f, 8);  gsub(/ /, "", npu); continue }\n'
        '                        if (f ~ /^cpu_us=/)   '
        '{ cpu = substr(f, 8);  gsub(/ /, "", cpu); continue }\n'
        '                        if (f ~ /^total_us=/) '
        '{ tot = substr(f, 10); gsub(/ /, "", tot); continue }\n'
        '                    }\n'
        '                    if (tot != "") print proj "," var "," n "," t "," mt "," mode "," p "," run "," tot "," npu "," cpu "," rc\n'
        '                }\' "$LOG" >> "$CSV"')
    s = s[:start] + new_awk + s[end:]

if s == orig:
    print('[NOTE] nothing to patch -- this script is already the fixed one')
else:
    open(p, 'w', encoding='utf-8').write(s)
    print('[OK] patched', p)
PYEOF

bash -n "$TARGET" && echo "[OK] syntax valid" || echo "[ERROR] the patched script does not parse"
grep -n 'CAMPDIR=\|^CSV=\|LOG="$CAMPDIR\|awk -v var=' "$TARGET"

