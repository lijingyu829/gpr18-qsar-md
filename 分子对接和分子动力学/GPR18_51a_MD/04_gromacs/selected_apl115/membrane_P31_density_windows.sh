#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
NDX="$OUT/membrane_P31_only.ndx"
run() {
  local rep="$1" tpr="$2" xtc="$3" window="$4" begin="$5" end="$6"
  printf '0\n0\n' | "$GMX" density -f "$xtc" -s "$tpr" -n "$NDX" -center -d Z -sl 200 -dens number -b "$begin" -e "$end" -dt 100 -o "$OUT/P31_density_rep${rep}_${window}.xvg" > "$OUT/P31_density_rep${rep}_${window}.log" 2>&1
  printf 'rep%s %s done\n' "$rep" "$window"
}
run 1 "$ROOT/production_rep1_100ns.tpr" "$ROOT/production_rep1_100ns.xtc" 0to20 0 20000
run 1 "$ROOT/production_rep1_100ns.tpr" "$ROOT/production_rep1_100ns.xtc" 80to100 80000 100000
run 2 "$ROOT/rep2_60ns/production_rep2_100ns.tpr" "$ROOT/rep2_60ns/production_rep2_60ns.xtc" 0to20 0 20000
run 2 "$ROOT/rep2_60ns/production_rep2_100ns.tpr" "$ROOT/rep2_60ns/production_rep2_60ns.xtc" 80to100 80000 100000
run 3 "$ROOT/rep3_100ns/production_rep3_100ns.tpr" "$ROOT/rep3_100ns/production_rep3_100ns.xtc" 0to20 0 20000
run 3 "$ROOT/rep3_100ns/production_rep3_100ns.tpr" "$ROOT/rep3_100ns/production_rep3_100ns.xtc" 80to100 80000 100000
