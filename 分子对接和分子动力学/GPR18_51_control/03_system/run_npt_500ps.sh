#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
WORK=/home/qsargpu/gpr18_51_control
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
cp "$PROJECT/npt_500ps_strong.mdp" "$WORK/"
cd "$WORK"
test -s nvt_200ps_strong.gro
test -s nvt_200ps_strong.cpt
"$GMX" grompp -f npt_500ps_strong.mdp -c nvt_200ps_strong.gro -t nvt_200ps_strong.cpt -r nvt_200ps_strong.gro -p GPR18_51_POPC_CHL1_equil.top -o npt_500ps_strong.tpr -maxwarn 0 > "$PROJECT/grompp_npt_500ps_strong.log" 2>&1
"$GMX" mdrun -deffnm npt_500ps_strong -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > "$PROJECT/mdrun_npt_500ps_strong.log" 2>&1
test -s npt_500ps_strong.gro
cp npt_500ps_strong.log "$PROJECT/"
echo '51 NPT 500ps complete'
