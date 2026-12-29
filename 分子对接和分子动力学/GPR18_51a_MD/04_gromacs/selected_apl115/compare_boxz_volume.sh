#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
run() {
 local rep="$1" edr="$2"
 printf 'Box-Z\nVolume\n0\n' | "$GMX" energy -f "$edr" -o "$OUT/boxz_volume_rep${rep}.xvg" > "$OUT/boxz_volume_rep${rep}.log" 2>&1
 printf 'rep%s done\n' "$rep"
}
run 1 "$ROOT/production_rep1_100ns.edr"
run 2 "$ROOT/rep2_60ns/production_rep2_60ns.edr"
run 3 "$ROOT/rep3_100ns/production_rep3_100ns.edr"
