"""Replace only the ligand in the validated 51a membrane packing with author 51.

This creates an independent starting configuration. It does not reuse 51a's
equilibrated coordinates or modify any 51a input.
"""

from pathlib import Path
import json
import numpy as np
from rdkit import Chem

PROJECT = Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control')
SOURCE = PROJECT / '01_audit/compound51_author_ligand_neutral.sdf'
MOL2 = PROJECT / '02_ligand_params/GPR18_51_neutral.acpype/GPR18_51_neutral_bcc_gaff2.mol2'
PAPER_RECEPTOR = Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/01_docking/GPR18_paper_homology_receptor.pdb')
FRAME = Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_MD/03_complex/final_system_verified/GPR18_51_preoriented_complex.pdb')
PACKED = Path('/home/qsargpu/gpr18_51a_apl115/GPR18_51a_POPC_CHL1_ready_protein_decimal.pdb')
OUTPUT = Path('/home/qsargpu/gpr18_51_control/GPR18_51_POPC_CHL1_ready_protein_decimal.pdb')


def ca_dict(path):
    result = {}
    for line in path.open(errors='replace'):
        if line.startswith('ATOM  ') and line[12:16].strip() == 'CA':
            result[int(line[22:26])] = (line[17:20], np.array([float(line[i:i+8]) for i in (30, 38, 46)]))
    return result


mol = Chem.SDMolSupplier(str(SOURCE), removeHs=False)[0]
assert mol is not None and mol.GetNumAtoms() == 56 and Chem.GetFormalCharge(mol) == 0
lines = MOL2.read_text().splitlines()
atoms = [x.split() for x in lines[lines.index('@<TRIPOS>ATOM') + 1:lines.index('@<TRIPOS>BOND')] if x.strip()]
assert len(atoms) == mol.GetNumAtoms()
for atom, fields in zip(mol.GetAtoms(), atoms):
    assert atom.GetSymbol().upper() == fields[1].rstrip('0123456789').upper(), (atom.GetIdx(), atom.GetSymbol(), fields[1])
names = [fields[1] for fields in atoms]
assert len(set(names)) == len(names)

paper_ca, frame_ca = ca_dict(PAPER_RECEPTOR), ca_dict(FRAME)
ranges = ((23, 48), (56, 84), (91, 124), (135, 158), (178, 194), (230, 256), (266, 290))
core = [i for i in sorted(paper_ca.keys() & frame_ca.keys())
        if paper_ca[i][0] == frame_ca[i][0] and any(lo <= i <= hi for lo, hi in ranges)]
assert len(core) == 182, len(core)
moving = np.array([paper_ca[i][1] for i in core])
target = np.array([frame_ca[i][1] for i in core])
mc, tc = moving.mean(axis=0), target.mean(axis=0)
u, _, vt = np.linalg.svd((moving - mc).T @ (target - tc))
d = np.eye(3)
d[-1, -1] = np.linalg.det(u @ vt)
rotation = u @ d @ vt
fit_rmsd = float(np.sqrt(np.mean(np.sum(((moving - mc) @ rotation + tc - target) ** 2, axis=1))))
assert fit_rmsd < 3.0
xyz = (mol.GetConformer().GetPositions() - mc) @ rotation + tc

template = PACKED.read_text(errors='replace').splitlines(keepends=True)
ligand_indices = [i for i, line in enumerate(template) if line.startswith(('ATOM  ', 'HETATM')) and line[17:20] == 'UNL']
assert len(ligand_indices) == 56
old_names = [template[i][12:16].strip() for i in ligand_indices]
assert len(set(old_names)) == 56
first_protein = next(line for line in template if line.startswith('ATOM  ') and line[17:20] == 'ASP')
paper_first = next(line for line in PAPER_RECEPTOR.open() if line.startswith('ATOM  '))
expected_first = (np.array([float(paper_first[j:j+8]) for j in (30, 38, 46)]) - mc) @ rotation + tc
actual_first = np.array([float(first_protein[j:j+8]) for j in (30, 38, 46)])
assert np.linalg.norm(expected_first - actual_first) < 0.01, 'Packed protein has unexpected reference frame'

heavy_idx = [i for i, atom in enumerate(mol.GetAtoms()) if atom.GetSymbol() != 'H']
lig_heavy = xyz[heavy_idx]
by_type = {}
for line in template:
    if not line.startswith(('ATOM  ', 'HETATM')) or line[17:20] == 'UNL':
        continue
    element = line[76:78].strip().upper()
    if element in ('H', 'D') or line[12:16].strip().upper().startswith('H'):
        continue
    residue = line[17:20].strip()
    category = 'protein' if residue in {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'HID', 'HIE', 'HIP', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'} else ('water' if residue in {'WAT', 'HOH', 'TP3'} else ('ion' if residue in {'Na+', 'Cl-', 'NA', 'CL'} else 'lipid'))
    by_type.setdefault(category, []).append([float(line[j:j+8]) for j in (30, 38, 46)])

contacts = {}
for category, other in by_type.items():
    other = np.array(other)
    closest = float('inf')
    under_2 = 0
    for start in range(0, len(other), 10000):
        dist = np.linalg.norm(lig_heavy[:, None, :] - other[None, start:start+10000, :], axis=2)
        closest = min(closest, float(dist.min()))
        under_2 += int(np.count_nonzero(dist < 2.0))
    contacts[category] = {'minimum_heavy_distance_A': closest, 'pairs_under_2_A': under_2, 'other_heavy_atoms': len(other)}
assert contacts['protein']['minimum_heavy_distance_A'] > 2.0, contacts['protein']

for idx, atom, name, pos in zip(ligand_indices, mol.GetAtoms(), names, xyz):
    line = template[idx]
    element = atom.GetSymbol().upper()
    template[idx] = line[:12] + f'{name:4s}' + line[16:30] + ''.join(f'{v:8.3f}' for v in pos) + line[54:76] + f'{element:>2s}' + line[78:]
OUTPUT.write_text(''.join(template))
report = {
    'ligand': 'compound 51 neutral, original author pose',
    'parameter_mol2': str(MOL2), 'template_membrane': str(PACKED), 'output': str(OUTPUT),
    'ligand_atoms': len(names), 'ligand_charge': 0,
    'core_CA_count': len(core), 'orientation_fit_RMSD_A': fit_rmsd,
    'protein_frame_first_atom_error_A': float(np.linalg.norm(expected_first - actual_first)),
    'contacts_before_minimization': contacts,
    'requires_repacking_or_removal_of_overlap': any(v['pairs_under_2_A'] for k, v in contacts.items() if k != 'protein'),
}
(PROJECT / '03_system/packing_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
