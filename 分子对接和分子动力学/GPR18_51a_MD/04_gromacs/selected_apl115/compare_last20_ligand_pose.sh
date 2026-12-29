#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
NDX="$ROOT/production_rep1_100ns_analysis.ndx"
REF="$ROOT/production_rep1_100ns.gro"
run() {
  local rep="$1" traj="$2"
  printf '3\n23\n' | "$GMX" rms -s "$REF" -f "$traj" -n "$NDX" -o "$OUT/last20_ref1_final_vs_rep${rep}.xvg" -b 80000 -e 100000 -dt 100 -tu ps > "$OUT/last20_ref1_final_vs_rep${rep}.log" 2>&1
  printf 'rep%s done\n' "$rep"
}
run 1 "$ROOT/production_rep1_100ns.xtc"
run 2 "$ROOT/rep2_60ns/production_rep2_60ns.xtc"
run 3 "$ROOT/rep3_100ns/production_rep3_100ns.xtc"
