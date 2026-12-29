#!/usr/bin/env bash
set -euo pipefail
cd /home/qsargpu/gpr18_51a_apl115/rep3_100ns
GMX=/home/qsargpu/opt/gromacs_gpu/bin/gmx
printf '3\n23\n' | "$GMX" rms -s production_rep3_100ns.tpr -f production_rep3_100ns.xtc -n rep3_analysis.ndx -o production_rep3_100ns_ligand_receptor_fit_rmsd.xvg -tu ns > analyze_rep3_ligand_rmsd.log 2>&1
printf '3\n3\n' | "$GMX" rms -s production_rep3_100ns.tpr -f production_rep3_100ns.xtc -n rep3_analysis.ndx -o production_rep3_100ns_protein_CA_rmsd.xvg -tu ns > analyze_rep3_protein_CA_rmsd.log 2>&1
printf '23\n2\n' | "$GMX" mindist -f production_rep3_100ns.xtc -s production_rep3_100ns.tpr -n rep3_analysis.ndx -od production_rep3_100ns_ligand_protein_heavy_mindist.xvg -on production_rep3_100ns_ligand_protein_heavy_contacts_4A.xvg -d 0.4 -tu ns > analyze_rep3_contacts.log 2>&1
printf 'Temperature\nPressure\nBox-X\nBox-Y\nDensity\n0\n' | "$GMX" energy -f production_rep3_100ns.edr -o production_rep3_100ns_all_energy.xvg > production_rep3_100ns_all_energy_summary.log 2>&1
cp -f rep3_analysis.ndx production_rep3_100ns_ligand_receptor_fit_rmsd.xvg production_rep3_100ns_protein_CA_rmsd.xvg production_rep3_100ns_ligand_protein_heavy_mindist.xvg production_rep3_100ns_ligand_protein_heavy_contacts_4A.xvg production_rep3_100ns_all_energy.xvg production_rep3_100ns_all_energy_summary.log analyze_rep3_ligand_rmsd.log analyze_rep3_protein_CA_rmsd.log analyze_rep3_contacts.log /mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/rep3_100ns/
printf '%s\n' 'REP3_ANALYSIS_COMPLETE'
