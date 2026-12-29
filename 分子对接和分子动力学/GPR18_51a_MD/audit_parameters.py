"""Verify the parameterized 51a graph and charges against the source SDF."""

from pathlib import Path
from collections import Counter
import json
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

here = Path(__file__).resolve().parent
source = Chem.SDMolSupplier(str(here / "01_docking" / "51a_neutral_3d_mmff.sdf"), removeHs=False)[0]
assert source is not None
mol2 = here / "02_ligand_params" / "GPR18_51a.acpype" / "GPR18_51a_bcc_gaff2.mol2"
lines = mol2.read_text().splitlines()
atom_rows = [line.split() for line in lines[lines.index("@<TRIPOS>ATOM") + 1:lines.index("@<TRIPOS>BOND")] if line.strip()]
bond_end = next((i for i in range(lines.index("@<TRIPOS>BOND") + 1, len(lines)) if lines[i].startswith("@<TRIPOS>")), len(lines))
bond_rows = [line.split() for line in lines[lines.index("@<TRIPOS>BOND") + 1:bond_end] if line.strip()]
source_bonds = {tuple(sorted((bond.GetBeginAtomIdx() + 1, bond.GetEndAtomIdx() + 1))) for bond in source.GetBonds()}
param_bonds = {tuple(sorted((int(row[1]), int(row[2])))) for row in bond_rows}
atom_symbols = [atom.GetSymbol().upper() for atom in source.GetAtoms()]
param_symbols = [row[1].rstrip("0123456789").upper() for row in atom_rows]
charges = [float(row[-1]) for row in atom_rows]
itp = (here / "02_ligand_params" / "GPR18_51a.acpype" / "GPR18_51a_GMX.itp").read_text()
report = {
    "source_formula": rdMolDescriptors.CalcMolFormula(source),
    "source_formal_charge": Chem.GetFormalCharge(source),
    "source_atom_count": source.GetNumAtoms(),
    "parameter_atom_count": len(atom_rows),
    "source_bond_count": source.GetNumBonds(),
    "parameter_bond_count": len(bond_rows),
    "element_order_matches": atom_symbols == param_symbols,
    "bond_graph_matches": source_bonds == param_bonds,
    "parameter_element_counts": dict(Counter(param_symbols)),
    "am1_bcc_charge_sum": sum(charges),
    "gromacs_itp_has_56_atom_final_charge": "qtot -0.000" in itp,
}
assert report["source_formula"] == "C24H23FN6O2"
assert report["source_formal_charge"] == 0
assert report["source_atom_count"] == report["parameter_atom_count"] == 56
assert report["source_bond_count"] == report["parameter_bond_count"] == 60
assert report["element_order_matches"] and report["bond_graph_matches"]
assert abs(report["am1_bcc_charge_sum"]) < 0.002
(here / "02_ligand_params" / "parameter_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
