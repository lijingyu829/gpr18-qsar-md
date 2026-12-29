#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
WORK=/home/qsargpu/gpr18_51_control
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
cp "$PROJECT/nvt_200ps_strong.mdp" "$WORK/"
cd "$WORK"
"$GMX" grompp -f nvt_200ps_strong.mdp -c minimization.gro -r minimization.gro -p GPR18_51_POPC_CHL1_equil.top -o nvt_200ps_strong.tpr -maxwarn 0 > "$PROJECT/grompp_nvt_200ps_strong.log" 2>&1
"$GMX" mdrun -deffnm nvt_200ps_strong -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > "$PROJECT/mdrun_nvt_200ps_strong.log" 2>&1
test -s nvt_200ps_strong.gro
cp nvt_200ps_strong.log "$PROJECT/"
echo '51 NVT 200ps complete'
