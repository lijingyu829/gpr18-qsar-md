# GPR18 QSAR and molecular simulation data

This repository contains the authors' code, original project data, and selected numerical results. See 文件说明.md for the scope and limitations. 

## Published receptor input

The following three files are intentionally not redistributed here:

- 分子对接和分子动力学/GPR18_51_MD/03_complex/paper_reference/jm3c02423_si_002.pdb
- 分子对接和分子动力学/GPR18_51a_MD/01_docking/GPR18_paper_homology_receptor.pdb
- 分子对接和分子动力学/GPR18_51a_MD/01_docking/GPR18_paper_receptor.pdbqt

Obtain the published compound-51 GPR18 model from the Supporting Information of Mahardhika et al., Journal of Medicinal Chemistry (2024), DOI: 10.1021/acs.jmedchem.3c02423, https://pubs.acs.org/doi/10.1021/acs.jmedchem.3c02423 . Save it as the first file at the path above. With RDKit and Open Babel installed, run 分子对接和分子动力学/GPR18_51a_MD/prepare_docking.py from the repository root to generate the two receptor files locally. This script also prepares the 51a ligand and docking box. Scripts that read the published model or derived receptor files require these local preparation steps.

