"""Audit the published compound-51 pose before preparing a matched control."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
PAPER = BASE / 'GPR18_51_MD/03_complex/paper_reference/jm3c02423_si_002.pdb'
RECEPTOR = BASE / 'GPR18_51a_MD/01_docking/GPR18_paper_homology_receptor.pdb'
SOURCE = BASE / '51.mol2'

lines = PAPER.read_text(errors='replace').splitlines()
ligand_lines = [x for x in lines if x.startswith('HETATM') and x[17:20] == 'UNK']
ligand_ids = {int(x[6:11]) for x in ligand_lines}
assert len(ligand_lines) == 56 and len(ligand_ids) == 56
connect_lines = []
for line in lines:
    if not line.startswith('CONECT'):
        continue
    ids = [int(line[i:i+5]) for i in range(6,len(line),5) if line[i:i+5].strip()]
    if ids and ids[0] in ligand_ids:
        assert all(x in ligand_ids for x in ids)
        connect_lines.append(line)
ligand_block = '\n'.join(ligand_lines + connect_lines + ['END']) + '\n'
(OUT/'compound51_author_ligand.pdb').write_text(ligand_block)
mol = Chem.MolFromPDBBlock(ligand_block, removeHs=False, sanitize=False, proximityBonding=False)
assert mol is not None and mol.GetNumAtoms() == 56
Chem.SanitizeMol(mol)
smiles = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
formula = rdMolDescriptors.CalcMolFormula(mol)
charge = Chem.GetFormalCharge(mol)
heavy = [a for a in mol.GetAtoms() if a.GetSymbol() != 'H']
assert len(heavy) == 33
assert formula == 'C24H23ClN6O2', formula
assert charge == 0, charge
with Chem.SDWriter(str(OUT/'compound51_author_ligand_neutral.sdf')) as writer:
    writer.write(mol)
Chem.MolToMolFile(mol, str(OUT/'compound51_neutral_for_acpype.mdl'))

source_elements = []
section = None
for line in SOURCE.read_text(errors='replace').splitlines():
    if line.startswith('@<TRIPOS>'):
        section = line[9:]
        continue
    if section == 'ATOM' and line.split():
        source_elements.append(line.split()[5].split('.')[0].capitalize())
assert Counter(source_elements) == Counter(a.GetSymbol() for a in heavy)

def protein_ca(path):
    result = {}
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('ATOM  ') and line[12:16].strip() == 'CA':
            result[int(line[22:26])] = (line[17:20], np.array([float(line[i:i+8]) for i in (30,38,46)]))
    return result

author_ca, target_ca = protein_ca(PAPER), protein_ca(RECEPTOR)
common = sorted(author_ca.keys() & target_ca.keys())
assert len(common) == 278
assert all(author_ca[i][0] == target_ca[i][0] for i in common)
delta = np.array([author_ca[i][1]-target_ca[i][1] for i in common])
same_frame_ca_rmsd_A = float(np.sqrt(np.mean(np.sum(delta*delta,axis=1))))
assert same_frame_ca_rmsd_A < 0.005, same_frame_ca_rmsd_A

lig_heavy_xyz = np.array([np.array([float(line[i:i+8]) for i in (30,38,46)]) for line in ligand_lines if line[76:78].strip().upper() != 'H'])
prot_heavy_xyz = np.array([np.array([float(line[i:i+8]) for i in (30,38,46)]) for line in lines if line.startswith('ATOM  ') and line[76:78].strip().upper() != 'H'])
minimum_contact_A = float(np.linalg.norm(lig_heavy_xyz[:,None,:]-prot_heavy_xyz[None,:,:],axis=2).min())
report = {
    'published_source': str(PAPER), 'source_2d_mol2': str(SOURCE),
    'ligand_formula': formula, 'formal_charge': charge, 'canonical_smiles': smiles,
    'validated_sdf': str(OUT/'compound51_author_ligand_neutral.sdf'),
    'validated_mdl_for_acpype': str(OUT/'compound51_neutral_for_acpype.mdl'),
    'total_atoms': mol.GetNumAtoms(), 'heavy_atoms': len(heavy),
    'author_receptor_CA_count': len(author_ca), '51a_receptor_CA_count': len(target_ca),
    'same_frame_receptor_CA_RMSD_A': same_frame_ca_rmsd_A,
    'author_pose_min_protein_ligand_heavy_distance_A': minimum_contact_A,
    'note': 'Published compound-51 pose is a modeled GPR18 complex, not an experimental ligand-bound structure. Old GPR18_51_MD had a separate 331-residue AlphaFold receptor and +1 ligand protonation, so it is not the matched control.'
}
(OUT/'audit_compound51.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,indent=2,ensure_ascii=False))
