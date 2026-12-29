#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
WORK=/home/qsargpu/gpr18_51_control
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
PY=/home/qsargpu/opt/acpype_env/bin/python
cp "$PROJECT/npt_1ns_weak.mdp" "$WORK/"
cd "$WORK"
test -s npt_500ps_strong.gro
test -s npt_500ps_strong.cpt
"$GMX" grompp -f npt_1ns_weak.mdp -c npt_500ps_strong.gro -t npt_500ps_strong.cpt -r npt_500ps_strong.gro -p GPR18_51_POPC_CHL1_equil.top -o npt_1ns_weak.tpr -maxwarn 0 > "$PROJECT/grompp_npt_1ns_weak.log" 2>&1
echo "grompp passed; starting weak NPT" > "$PROJECT/npt_1ns_weak.status"
"$GMX" mdrun -deffnm npt_1ns_weak -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > "$PROJECT/mdrun_npt_1ns_weak.log" 2>&1
test -s npt_1ns_weak.gro
"$PY" "$PROJECT/audit_minimization.py" "$WORK" npt_1ns_weak.gro > "$PROJECT/audit_npt_1ns_weak_stdout.json"
"$PY" "$PROJECT/audit_trajectory.py" "$WORK" npt_1ns_weak.xtc > "$PROJECT/audit_npt_1ns_weak_trajectory_summary.json"
cp npt_1ns_weak.log audit_npt_1ns_weak.json audit_npt_1ns_weak_trajectory.json "$PROJECT/"
cp npt_1ns_weak.tpr npt_1ns_weak.gro npt_1ns_weak.cpt npt_1ns_weak.edr npt_1ns_weak.xtc "$PROJECT/checkpoints/"
echo "weak NPT complete; await human review before unrestrained NPT" > "$PROJECT/npt_1ns_weak.status"
