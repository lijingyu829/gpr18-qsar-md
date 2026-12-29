#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
WORK=/home/qsargpu/gpr18_51_control
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
cp "$PROJECT/minimization.mdp" "$WORK/"
cd "$WORK"
"$GMX" grompp -f minimization.mdp -c soft_repaired.gro -p GPR18_51_POPC_CHL1_gmx.top -o minimization.tpr -maxwarn 0 > "$PROJECT/grompp_minimization.log" 2>&1
"$GMX" mdrun -deffnm minimization -nb gpu -pme cpu -ntmpi 1 -ntomp 8 > "$PROJECT/mdrun_minimization.log" 2>&1
test -s minimization.gro
cp minimization.log "$PROJECT/"
echo '51 membrane energy minimization complete'
