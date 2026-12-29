"""Map the docked 51a pose to GAFF atom order and the old membrane frame.

The former GPR18-51 system supplies only the membrane orientation. Its receptor
and ligand are not copied into the new model. The published GPR18 receptor is
aligned by corresponding helical CA atoms, and all ligand atoms are generated
from the verified 51a graph with docked heavy-atom coordinates.
"""

from pathlib import Path
import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCK = HERE / "01_docking"
PARAM = HERE / "02_ligand_params" / "GPR18_51a.acpype"
OUT = HERE / "03_complex"
OUT.mkdir(exist_ok=True)
OLD = ROOT / "分子对接和分子动力学" / "GPR18_51_MD" / "03_complex" / "final_system_verified" / "GPR18_51_preoriented_complex.pdb"


def pdbqt_atoms(path, first_model=False):
    atoms = {}
    for line in path.read_text().splitlines():
        if first_model and line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")):
            serial = int(line[6:11])
            atoms[serial] = (line[12:16].strip()[0].upper(), np.array([float(line[i:i + 8]) for i in (30, 38, 46)]))
    return atoms


def ca_dict(path):
    atoms = {}
    for line in path.read_text().splitlines():
        if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
            atoms[int(line[22:26])] = (line[17:20], np.array([float(line[i:i + 8]) for i in (30, 38, 46)]))
    return atoms


source = Chem.SDMolSupplier(str(DOCK / "51a_neutral_3d_mmff.sdf"), removeHs=False)[0]
assert source is not None and source.GetNumAtoms() == 56
mol2_lines = (PARAM / "GPR18_51a_bcc_gaff2.mol2").read_text().splitlines()
atom_lines = mol2_lines[mol2_lines.index("@<TRIPOS>ATOM") + 1:mol2_lines.index("@<TRIPOS>BOND")]
mol2_atoms = [line.split() for line in atom_lines if line.strip()]
assert len(mol2_atoms) == 56
for atom, fields in zip(source.GetAtoms(), mol2_atoms):
    assert atom.GetSymbol().upper() == fields[1].rstrip("0123456789").upper()

initial = pdbqt_atoms(DOCK / "51a_neutral.pdbqt")
pose = pdbqt_atoms(DOCK / "51a_seed_10003.pdbqt", first_model=True)
assert set(initial) == set(pose)
source_xyz = source.GetConformer().GetPositions()
mapped = {}
used = set()
for serial, (element, xyz) in initial.items():
    if element == "H":
        continue
    candidates = [(float(np.linalg.norm(xyz - source_xyz[i])), i)
                  for i, atom in enumerate(source.GetAtoms())
                  if atom.GetSymbol().upper() == element and i not in used]
    distance, index = min(candidates)
    assert distance < 0.003, (serial, distance)
    mapped[index] = pose[serial][1]
    used.add(index)
assert len(mapped) == 33

for index, xyz in mapped.items():
    source.GetConformer().SetAtomPosition(index, xyz)
properties = AllChem.MMFFGetMoleculeProperties(source)
ff = AllChem.MMFFGetMoleculeForceField(source, properties)
for index in mapped:
    ff.AddFixedPoint(index)
ff.Initialize()
ff.Minimize(maxIts=1000)
pose_xyz = np.asarray(ff.Positions()).reshape(-1, 3)
for index in mapped:
    assert np.linalg.norm(pose_xyz[index] - mapped[index]) < 0.001

paper = DOCK / "GPR18_paper_homology_receptor.pdb"
paper_ca, old_ca = ca_dict(paper), ca_dict(OLD)
ranges = ((23, 48), (56, 84), (91, 124), (135, 158), (178, 194), (230, 256), (266, 290))
core = [i for i in sorted(set(paper_ca) & set(old_ca))
        if paper_ca[i][0] == old_ca[i][0] and any(lo <= i <= hi for lo, hi in ranges)]
assert len(core) >= 170
moving = np.array([paper_ca[i][1] for i in core])
target = np.array([old_ca[i][1] for i in core])
mc, tc = moving.mean(axis=0), target.mean(axis=0)
u, _, vt = np.linalg.svd((moving - mc).T @ (target - tc))
d = np.eye(3)
d[-1, -1] = np.linalg.det(u @ vt)
rotation = u @ d @ vt


def transform(xyz):
    return (np.asarray(xyz) - mc) @ rotation + tc


rmsd = float(np.sqrt(np.mean(np.sum((transform(moving) - target) ** 2, axis=1))))
assert rmsd < 3.0
protein_lines = []
protein_xyz = []
for line in paper.read_text().splitlines():
    if line.startswith("ATOM  "):
        xyz = transform([float(line[i:i + 8]) for i in (30, 38, 46)])
        protein_xyz.append(xyz)
        protein_lines.append(line[:30] + "".join(f"{x:8.3f}" for x in xyz) + line[54:])
assert len(protein_lines) > 2000
# The published receptor has HD1, but no HE2, on each of its three HIS
# residues. Amber's generic HIS defaults to HIE and rejects the existing HD1.
histidines = {}
for line in protein_lines:
    if line[17:20] == "HIS":
        histidines.setdefault(int(line[22:26]), set()).add(line[12:16].strip())
histidine_names = {}
for resid, names in histidines.items():
    if "HD1" in names and "HE2" in names:
        histidine_names[resid] = "HIP"
    elif "HD1" in names:
        histidine_names[resid] = "HID"
    elif "HE2" in names:
        histidine_names[resid] = "HIE"
    else:
        raise ValueError(f"Histidine {resid} has no explicit tautomer hydrogen")
protein_lines = [line[:17] + histidine_names[int(line[22:26])] + line[20:]
                 if line[17:20] == "HIS" else line for line in protein_lines]
ligand_xyz = np.array([transform(x) for x in pose_xyz])
protein_xyz = np.array(protein_xyz)
protein_heavy = np.array([xyz for xyz, line in zip(protein_xyz, protein_lines)
                          if line[76:78].strip().upper() not in ("H", "D")])
ligand_heavy = ligand_xyz[[i for i, atom in enumerate(source.GetAtoms()) if atom.GetSymbol() != "H"]]
distances = np.linalg.norm(ligand_heavy[:, None, :] - protein_heavy[None, :, :], axis=2)
min_distance = float(distances.min())
clashes = int(np.sum(distances < 2.0))

ligand_lines = []
for index, (fields, xyz) in enumerate(zip(mol2_atoms, ligand_xyz), 1):
    element = source.GetAtomWithIdx(index - 1).GetSymbol().upper()
    name = fields[1]
    ligand_lines.append(f"HETATM{index:5d} {name:4s} UNL B   1    " +
                        "".join(f"{x:8.3f}" for x in xyz) +
                        f"  1.00  0.00          {element:>2s}")
complex_path = OUT / "GPR18_51a_preoriented_complex.pdb"
complex_path.write_text("\n".join(protein_lines + ["TER"] + ligand_lines + ["TER", "END"]) + "\n")
report = {
    "source_ligand": str(DOCK / "51a_neutral_3d_mmff.sdf"),
    "docked_pose": str(DOCK / "51a_seed_10003.pdbqt") + " model 1",
    "protein": str(paper),
    "orientation_reference": str(OLD),
    "core_CA_count": len(core),
    "core_CA_fit_RMSD_A": rmsd,
    "ligand_heavy_atoms": len(mapped),
    "ligand_total_atoms": source.GetNumAtoms(),
    "protein_atoms": len(protein_lines),
    "histidine_tautomers_from_input_hydrogens": histidine_names,
    "minimum_ligand_protein_heavy_distance_A": min_distance,
    "ligand_protein_heavy_pairs_under_2_A": clashes,
    "ligand_z_range_A": [float(ligand_xyz[:, 2].min()), float(ligand_xyz[:, 2].max())],
    "output": str(complex_path),
}
(OUT / "orientation_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
