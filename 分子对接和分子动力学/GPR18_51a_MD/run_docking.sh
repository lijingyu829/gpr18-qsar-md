#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/01_docking"

for seed in 10001 10002 10003; do
  vina \
    --receptor GPR18_paper_receptor.pdbqt \
    --ligand 51a_neutral.pdbqt \
    --config vina_box.txt \
    --seed "$seed" \
    --cpu 8 \
    --exhaustiveness 16 \
    --num_modes 20 \
    --energy_range 6 \
    --out "51a_seed_${seed}.pdbqt" \
    > "51a_seed_${seed}.log" 2>&1
  printf 'seed %s: ' "$seed"
  sed -n '/^   1 /p' "51a_seed_${seed}.log" | head -1
done
