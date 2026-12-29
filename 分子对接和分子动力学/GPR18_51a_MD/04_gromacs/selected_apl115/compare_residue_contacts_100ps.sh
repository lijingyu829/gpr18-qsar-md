#!/usr/bin/env bash
set -euo pipefail
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
PROJECT=/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115
analyze() {
    local work="$1" tpr="$2" xtc="$3" ndx="$4" dest="$5" tag="$6"
    cd "$work"
    printf '2\n23\n' | "$GMX" mindist -f "$xtc" -s "$tpr" -n "$ndx" -od "${tag}_min_100ps.xvg" -or "${tag}_residue_100ps.xvg" -respertime -dt 100 -tu ps > "${tag}_analysis.log" 2>&1
    cp -f "${tag}_min_100ps.xvg" "${tag}_residue_100ps.xvg" "${tag}_analysis.log" "$dest/"
    printf '%s done\n' "$tag"
}
analyze /home/qsargpu/gpr18_51a_apl115 production_rep1_100ns.tpr production_rep1_100ns.xtc production_rep1_100ns_analysis.ndx "$PROJECT" rep1
analyze /home/qsargpu/gpr18_51a_apl115/rep2_60ns production_rep2_100ns.tpr production_rep2_60ns.xtc rep2_analysis.ndx "$PROJECT/rep2_60ns" rep2
analyze /home/qsargpu/gpr18_51a_apl115/rep3_100ns production_rep3_100ns.tpr production_rep3_100ns.xtc rep3_analysis.ndx "$PROJECT/rep3_100ns" rep3
