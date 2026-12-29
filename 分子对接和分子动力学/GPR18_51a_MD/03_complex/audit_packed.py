"""Audit ligand/protein retention and nonbonded heavy-atom overlaps."""

from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
from scipy.spatial import cKDTree

pdb = Path(sys.argv[1])
groups = {name: [] for name in ("protein", "ligand", "lipid", "water", "ion")}
atom_counts = Counter()
for line in pdb.open():
    if not line.startswith(("ATOM  ", "HETATM")):
        continue
    residue = line[17:20].strip()
    atom = line[12:16].strip()
    atom_counts[residue] += 1
    if atom.startswith("H") or (atom[:1].isdigit() and "H" in atom):
        continue
    try:
        xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
    except ValueError:
        continue
    if residue == "UNL":
        group = "ligand"
    elif residue in ("POP", "CHL", "POPC", "CHL1"):
        group = "lipid"
    elif residue in ("WAT", "TIP"):
        group = "water"
    elif residue in ("K+", "Cl-", "K", "Cl"):
        group = "ion"
    else:
        group = "protein"
    groups[group].append(xyz)

for key in groups:
    groups[key] = np.array(groups[key]).reshape(-1, 3)


def distances(a, b):
    if not len(groups[a]) or not len(groups[b]):
        return None
    nearest, _ = cKDTree(groups[b]).query(groups[a], k=1)
    return {"minimum_A": float(nearest.min()), "atoms_under_1p5_A": int(np.sum(nearest < 1.5)),
            "atoms_under_2_A": int(np.sum(nearest < 2.0)), "atoms_under_2p5_A": int(np.sum(nearest < 2.5))}


report = {"input": str(pdb), "raw_atom_counts_by_residue": dict(atom_counts),
          "heavy_atom_counts_by_group": {key: len(value) for key, value in groups.items()},
          "protein_lipid": distances("protein", "lipid"),
          "ligand_lipid": distances("ligand", "lipid"),
          "ligand_protein": distances("ligand", "protein"),
          "ligand_water": distances("ligand", "water"),
          "protein_water": distances("protein", "water")}
(pdb.parent / "packing_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
