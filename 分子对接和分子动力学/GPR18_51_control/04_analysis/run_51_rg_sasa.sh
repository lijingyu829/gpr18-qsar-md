#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
BASE=/home/qsargpu/gpr18_51_control/production_51_100ns
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis
"$GMX" gyrate -s "$BASE.tpr" -f "$BASE.xtc" -sel 'group "Protein"' -mode mass -b 80000 -dt 100 -xvg none -o "$OUT/protein_rg_51_last20_100ps.xvg" > "$OUT/protein_rg_51.log" 2>&1
"$GMX" sasa -s "$BASE.tpr" -f "$BASE.xtc" -surface 'group "Protein"' -output 'group "Protein"' -b 80000 -dt 100 -xvg none -o "$OUT/protein_sasa_51_last20_100ps.xvg" > "$OUT/protein_sasa_51.log" 2>&1
