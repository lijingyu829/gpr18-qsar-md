#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
RUN=/home/qsargpu/gpr18_51a_apl115/rep3_100ns
DST=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/rep3_100ns
PAUSE=/home/qsargpu/gpr18_51a_apl115/PAUSE_ALL_MD
PID=510
PREFIX=production_rep3_100ns
log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" >> "$RUN/rep3_completion_monitor.log"; }
copy_outputs() {
    local name
    mkdir -p "$DST"
    for name in "$@"; do
        if [[ -f "$RUN/$name" ]]; then cp -f "$RUN/$name" "$DST/"; fi
    done
}
log "Monitoring rep3 production PID $PID"
while kill -0 "$PID" 2>/dev/null; do
    if [[ -e "$PAUSE" ]]; then log 'Pause marker found; monitor stopped'; exit 0; fi
    sleep 30
done
if [[ -e "$PAUSE" ]]; then log 'Pause marker found after process stopped; monitor stopped'; exit 0; fi
cd "$RUN"
step=$("$GMX" dump -cp "$PREFIX.cpt" 2>/dev/null | awk '$1 == "step" && $2 == "=" {print $3}')
log "Production process stopped; checkpoint step $step"
copy_outputs "$PREFIX.cpt" "$PREFIX.xtc" "$PREFIX.edr" "$PREFIX.log" "$PREFIX.gro" "$PREFIX.tpr" mdrun_production_rep3_100ns_start.log mdrun_production_rep3_100ns_resume4.log
if [[ "$step" != 50000000 ]]; then log 'Rep3 incomplete; partial outputs backed up'; exit 1; fi
"$GMX" check -f "$PREFIX.xtc" > production_rep3_100ns_final_xtc_check.log 2>&1
"$GMX" check -e "$PREFIX.edr" > production_rep3_100ns_final_edr_check.log 2>&1
copy_outputs production_rep3_100ns_final_xtc_check.log production_rep3_100ns_final_edr_check.log
src_hash=$(sha256sum "$RUN/$PREFIX.cpt" | awk '{print $1}')
dst_hash=$(sha256sum "$DST/$PREFIX.cpt" | awk '{print $1}')
[[ "$src_hash" == "$dst_hash" ]]
log 'Rep3 completed 100 ns; trajectory and energy checks passed; backup checkpoint hash verified'
copy_outputs rep3_completion_monitor.log
