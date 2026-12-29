#!/usr/bin/env bash
set -euo pipefail
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51_control/03_system
WORK=/home/qsargpu/gpr18_51_control
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
PY=/home/qsargpu/opt/acpype_env/bin/python
cp "$PROJECT/npt_2ns_unrestrained_trial.mdp" "$WORK/"
cd "$WORK"
test -s npt_1ns_weak.gro
test -s npt_1ns_weak.cpt
"$GMX" grompp -f npt_2ns_unrestrained_trial.mdp -c npt_1ns_weak.gro -t npt_1ns_weak.cpt -p GPR18_51_POPC_CHL1_equil.top -o npt_2ns_unrestrained_trial.tpr -maxwarn 0 > "$PROJECT/grompp_npt_2ns_unrestrained_trial.log" 2>&1
echo "grompp passed; starting unrestrained NPT" > "$PROJECT/npt_2ns_unrestrained_trial.status"
"$GMX" mdrun -deffnm npt_2ns_unrestrained_trial -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > "$PROJECT/mdrun_npt_2ns_unrestrained_trial.log" 2>&1
test -s npt_2ns_unrestrained_trial.gro
"$PY" "$PROJECT/audit_minimization.py" "$WORK" npt_2ns_unrestrained_trial.gro > "$PROJECT/audit_npt_2ns_unrestrained_trial_stdout.json"
"$PY" "$PROJECT/audit_trajectory.py" "$WORK" npt_2ns_unrestrained_trial.xtc > "$PROJECT/audit_npt_2ns_unrestrained_trial_trajectory_summary.json"
cp npt_2ns_unrestrained_trial.log audit_npt_2ns_unrestrained_trial.json audit_npt_2ns_unrestrained_trial_trajectory.json "$PROJECT/"
cp npt_2ns_unrestrained_trial.tpr npt_2ns_unrestrained_trial.gro npt_2ns_unrestrained_trial.cpt npt_2ns_unrestrained_trial.edr npt_2ns_unrestrained_trial.xtc "$PROJECT/checkpoints/"
echo "unrestrained 2ns complete; await membrane and pocket QC" > "$PROJECT/npt_2ns_unrestrained_trial.status"
