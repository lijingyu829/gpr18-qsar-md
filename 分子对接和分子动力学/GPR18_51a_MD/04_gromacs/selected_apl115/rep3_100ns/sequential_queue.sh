#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
ROOT=/home/qsargpu/gpr18_51a_apl115
REP2="$ROOT/rep2_60ns"
REP3="$ROOT/rep3_100ns"
DST2=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/rep2_60ns
DST3=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/rep3_100ns
PAUSE="$ROOT/PAUSE_ALL_MD"
LOG="$REP3/sequential_queue.log"
log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" | tee -a "$LOG"; }
step_of() { "$GMX" dump -cp "$1" 2>/dev/null | awk '$1 == "step" && $2 == "=" {print $3}'; }
check_pause() { if [[ -e "$PAUSE" ]]; then log 'Pause marker found; queue stopped'; exit 0; fi; }
copy_existing() {
    local src="$1" dst="$2"; shift 2
    mkdir -p "$dst"
    local name
    for name in "$@"; do
        if [[ -f "$src/$name" ]]; then cp -f "$src/$name" "$dst/"; fi
    done
}
log 'Waiting for rep2 PID 410 to finish its 100 ns target'
while kill -0 410 2>/dev/null; do check_pause; sleep 30; done
check_pause
rep2_step=$(step_of "$REP2/production_rep2_60ns.cpt")
log "Rep2 stopped; checkpoint step: $rep2_step"
copy_existing "$REP2" "$DST2" production_rep2_60ns.cpt production_rep2_60ns.xtc production_rep2_60ns.edr production_rep2_60ns.log production_rep2_60ns.gro production_rep2_100ns.tpr mdrun_production_rep2_100ns_extend.log
if [[ "$rep2_step" != 50000000 ]]; then log 'Rep2 is incomplete; rep3 will not start'; exit 0; fi
"$GMX" check -f "$REP2/production_rep2_60ns.xtc" > "$REP2/production_rep2_100ns_final_xtc_check.log" 2>&1
"$GMX" check -e "$REP2/production_rep2_60ns.edr" > "$REP2/production_rep2_100ns_final_edr_check.log" 2>&1
copy_existing "$REP2" "$DST2" production_rep2_100ns_final_xtc_check.log production_rep2_100ns_final_edr_check.log
[[ "$(sha256sum "$REP2/production_rep2_60ns.cpt" | cut -d ' ' -f1)" == "$(sha256sum "$DST2/production_rep2_60ns.cpt" | cut -d ' ' -f1)" ]]
log 'Rep2 completed 100 ns; backup and checkpoint hash verified'
check_pause
cd "$REP3"
log 'Starting rep3 independent 200 ps NPT velocity reseed'
"$GMX" mdrun -deffnm rep3_reseed_npt_200ps -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > mdrun_rep3_reseed_npt_200ps.log 2>&1
reseed_step=$(step_of rep3_reseed_npt_200ps.cpt)
log "Rep3 reseed stopped; checkpoint step: $reseed_step"
copy_existing "$REP3" "$DST3" rep3_reseed_npt_200ps.cpt rep3_reseed_npt_200ps.gro rep3_reseed_npt_200ps.xtc rep3_reseed_npt_200ps.edr rep3_reseed_npt_200ps.log mdrun_rep3_reseed_npt_200ps.log
if [[ "$reseed_step" != 100000 ]]; then log 'Rep3 reseed incomplete; production will not start'; exit 0; fi
if grep -Eqi 'LINCS WARNING|Fatal error|constraint error' rep3_reseed_npt_200ps.log; then log 'Rep3 reseed warning detected; production will not start'; exit 1; fi
"$GMX" grompp -f production_rep3_100ns.mdp -c rep3_reseed_npt_200ps.gro -t rep3_reseed_npt_200ps.cpt -p GPR18_51a_POPC_CHL1_equil.top -o production_rep3_100ns.tpr -maxwarn 0 > grompp_production_rep3_100ns.log 2>&1
copy_existing "$REP3" "$DST3" production_rep3_100ns.tpr grompp_production_rep3_100ns.log
check_pause
log 'Starting rep3 100 ns production'
set +e
"$GMX" mdrun -deffnm production_rep3_100ns -nb gpu -pme gpu -ntmpi 1 -ntomp 8 > mdrun_production_rep3_100ns_start.log 2>&1
mdrun_status=$?
set -e
rep3_step=$(step_of production_rep3_100ns.cpt)
log "Rep3 production stopped; exit code: $mdrun_status; checkpoint step: $rep3_step"
copy_existing "$REP3" "$DST3" production_rep3_100ns.cpt production_rep3_100ns.xtc production_rep3_100ns.edr production_rep3_100ns.log production_rep3_100ns.gro mdrun_production_rep3_100ns_start.log
if [[ "$mdrun_status" != 0 || "$rep3_step" != 50000000 ]]; then log 'Rep3 incomplete; partial outputs backed up'; exit 1; fi
"$GMX" check -f production_rep3_100ns.xtc > production_rep3_100ns_final_xtc_check.log 2>&1
"$GMX" check -e production_rep3_100ns.edr > production_rep3_100ns_final_edr_check.log 2>&1
copy_existing "$REP3" "$DST3" production_rep3_100ns_final_xtc_check.log production_rep3_100ns_final_edr_check.log
[[ "$(sha256sum production_rep3_100ns.cpt | cut -d ' ' -f1)" == "$(sha256sum "$DST3/production_rep3_100ns.cpt" | cut -d ' ' -f1)" ]]
log 'Rep3 completed 100 ns; backup and checkpoint hash verified'
