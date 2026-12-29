#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
NDX="$ROOT/production_rep1_100ns_analysis.ndx"
GRO1="$ROOT/production_rep1_100ns.gro"
GRO2="$ROOT/rep2_60ns/production_rep2_60ns.gro"
GRO3="$ROOT/rep3_100ns/production_rep3_100ns.gro"
for pair in 1_1 1_2 1_3 2_2 2_3 3_3; do
  ref=${pair%_*}
  sample=${pair#*_}
  case "$ref" in 1) r="$GRO1";; 2) r="$GRO2";; 3) r="$GRO3";; esac
  case "$sample" in 1) f="$GRO1";; 2) f="$GRO2";; 3) f="$GRO3";; esac
  printf '3\n23\n' | "$GMX" rms -s "$r" -f "$f" -n "$NDX" -o "$OUT/final_pose_ref${ref}_vs_rep${sample}.xvg" -tu ps > "$OUT/final_pose_ref${ref}_vs_rep${sample}.log" 2>&1
  printf '%s done\n' "$pair"
done
