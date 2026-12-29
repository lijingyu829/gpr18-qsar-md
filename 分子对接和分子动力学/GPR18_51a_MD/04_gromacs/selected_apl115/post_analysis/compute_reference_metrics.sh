#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
OUT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/post_analysis
DIRS=(/home/qsargpu/gpr18_51a_apl115 /home/qsargpu/gpr18_51a_apl115/rep2_60ns /home/qsargpu/gpr18_51a_apl115/rep3_100ns)
TPRS=(production_rep1_100ns production_rep2_100ns production_rep3_100ns)
XTCS=(production_rep1_100ns production_rep2_60ns production_rep3_100ns)
for index in 0 1 2; do
  rep=$((index+1))
  dir=${DIRS[index]}
  "$GMX" gyrate -s "$dir/${TPRS[index]}.tpr" -f "$dir/${XTCS[index]}.xtc" \
    -sel 'group "Protein"' -mode mass -b 80000 -dt 100 -xvg none \
    -o "$OUT/protein_rg_rep${rep}_last20_100ps.xvg" > "$OUT/protein_rg_rep${rep}.log" 2>&1
  "$GMX" sasa -s "$dir/${TPRS[index]}.tpr" -f "$dir/${XTCS[index]}.xtc" \
    -surface 'group "Protein"' -output 'group "Protein"' -b 80000 -dt 100 -xvg none \
    -o "$OUT/protein_sasa_rep${rep}_last20_100ps.xvg" > "$OUT/protein_sasa_rep${rep}.log" 2>&1
  echo "Replicate $rep protein Rg and isolated-protein SASA complete"
done
