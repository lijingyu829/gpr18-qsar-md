#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
NDX="$OUT/membrane_PA_CH_selected.ndx"
run() {
 local rep="$1" tpr="$2" xtc="$3"
 printf '0\n' | "$GMX" trjconv -f "$xtc" -s "$tpr" -n "$NDX" -o "$OUT/PA_CH_rep${rep}_last20_100ps.gro" -b 80000 -e 100000 -dt 100 > "$OUT/PA_CH_rep${rep}_last20_100ps.log" 2>&1
 printf 'rep%s done\n' "$rep"
}
run 1 "$ROOT/production_rep1_100ns.tpr" "$ROOT/production_rep1_100ns.xtc"
run 2 "$ROOT/rep2_60ns/production_rep2_100ns.tpr" "$ROOT/rep2_60ns/production_rep2_60ns.xtc"
run 3 "$ROOT/rep3_100ns/production_rep3_100ns.tpr" "$ROOT/rep3_100ns/production_rep3_100ns.xtc"
