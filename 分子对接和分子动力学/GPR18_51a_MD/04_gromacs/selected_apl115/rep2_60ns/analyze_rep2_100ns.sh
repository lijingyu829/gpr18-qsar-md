#!/usr/bin/env bash
set -euo pipefail
cd /home/qsargpu/gpr18_51a_apl115/rep2_60ns
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
printf '3\n23\n' | "$GMX" rms -s production_rep2_100ns.tpr -f production_rep2_60ns.xtc -n rep2_analysis.ndx -o production_rep2_100ns_ligand_receptor_fit_rmsd.xvg -tu ns > analyze_rep2_ligand_rmsd.log 2>&1
printf '3\n3\n' | "$GMX" rms -s production_rep2_100ns.tpr -f production_rep2_60ns.xtc -n rep2_analysis.ndx -o production_rep2_100ns_protein_CA_rmsd.xvg -tu ns > analyze_rep2_protein_CA_rmsd.log 2>&1
printf '23\n2\n' | "$GMX" mindist -f production_rep2_60ns.xtc -s production_rep2_100ns.tpr -n rep2_analysis.ndx -od production_rep2_100ns_ligand_protein_heavy_mindist.xvg -on production_rep2_100ns_ligand_protein_heavy_contacts_4A.xvg -d 0.4 -tu ns > analyze_rep2_contacts.log 2>&1
