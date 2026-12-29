"""Prepare reproducible exploratory GPR18-51a docking inputs.

Requires Ubuntu python3-rdkit and Open Babel. The published GPR18-51
homology-model pose defines the search box, not the 51a coordinates.
"""

from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "01_docking"
OUT.mkdir(exist_ok=True)
SOURCE = ROOT / "分子对接和分子动力学" / "Autodock" / "51a.sdf"
PAPER = ROOT / "分子对接和分子动力学" / "GPR18_51_MD" / "03_complex" / "paper_reference" / "jm3c02423_si_002.pdb"

mol = Chem.SDMolSupplier(str(SOURCE), removeHs=False)[0]
if mol is None:
    raise SystemExit("Failed to read compound 51a SDF")
mol = Chem.AddHs(mol)
if Chem.GetFormalCharge(mol) != 0:
    raise SystemExit("51a source is not neutral; inspect protonation before docking")
if rdMolDescriptors.CalcMolFormula(mol) != "C24H23FN6O2":
    raise SystemExit(f"Unexpected 51a formula: {rdMolDescriptors.CalcMolFormula(mol)}")
mol.RemoveAllConformers()
status = AllChem.EmbedMolecule(mol, randomSeed=20261017, maxAttempts=100)
if status != 0:
    raise SystemExit("RDKit 3D embedding failed")
props = AllChem.MMFFGetMoleculeProperties(mol)
if props is None:
    raise SystemExit("MMFF parameters unavailable for 51a")
if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
    raise SystemExit("MMFF geometry did not converge")

ligand_sdf = OUT / "51a_neutral_3d_mmff.sdf"
writer = Chem.SDWriter(str(ligand_sdf))
writer.write(mol)
writer.close()

protein_lines, ligand_xyz = [], []
for line in PAPER.read_text(errors="replace").splitlines():
    if line.startswith("ATOM  "):
        protein_lines.append(line)
    elif line.startswith("HETATM") and line[17:20] == "UNK" and line[76:78].strip().upper() != "H":
        ligand_xyz.append(tuple(float(line[i:i + 8]) for i in (30, 38, 46)))
if len(ligand_xyz) != 33 or len(protein_lines) < 2000:
    raise SystemExit(f"Unexpected paper model contents: {len(protein_lines)} receptor atoms, {len(ligand_xyz)} ligand heavy atoms")
receptor_pdb = OUT / "GPR18_paper_homology_receptor.pdb"
receptor_pdb.write_text("\n".join(protein_lines) + "\nEND\n")
center = [sum(p[i] for p in ligand_xyz) / len(ligand_xyz) for i in range(3)]
box = {"center_x": center[0], "center_y": center[1], "center_z": center[2],
       "size_x": 24.0, "size_y": 24.0, "size_z": 24.0}
config = OUT / "vina_box.txt"
config.write_text("".join(f"{key} = {value:.3f}\n" for key, value in box.items()))

subprocess.run(["obabel", str(receptor_pdb), "-O", str(OUT / "GPR18_paper_receptor.pdbqt"), "-xr", "--partialcharge", "gasteiger"], check=True)
subprocess.run(["obabel", str(ligand_sdf), "-O", str(OUT / "51a_neutral.pdbqt"), "-h", "--partialcharge", "gasteiger"], check=True)

metadata = {"source_51a": str(SOURCE), "source_paper_receptor": str(PAPER),
            "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "molecular_weight": Descriptors.MolWt(mol),
            "formal_charge": Chem.GetFormalCharge(mol),
            "rdkit_seed": 20261017, "docking_box_angstrom": box,
            "note": "Exploratory pose preparation; protein/ligand protonation and MD topology require separate validation."}
(OUT / "provenance.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(metadata, ensure_ascii=False, indent=2))
