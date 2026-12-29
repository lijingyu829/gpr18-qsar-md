"""Track receptor-fitted ligand pose and close contacts over a GROMACS XTC."""

import json
import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import distance_array


work = Path(sys.argv[1])
trajectory = sys.argv[2]
u = mda.Universe(str(work / "GPR18_51a_POPC_CHL1_gmx.gro"), str(work / trajectory))
reference = mda.Universe(str(work / "GPR18_51a_POPC_CHL1_gmx.gro"))
ligand = u.select_atoms("resname UNL and not name H*")
protein_ca = u.select_atoms("protein and name CA")
protein_heavy = u.select_atoms("protein and not name H*")
ref_ligand = reference.atoms[ligand.indices].positions.copy()
ref_ca = reference.atoms[protein_ca.indices].positions.copy()
assert len(ligand) == 33 and len(protein_ca) == 278

frames = []
residue_contacts = {}
for ts in u.trajectory:
    moving = protein_ca.positions.copy()
    a, b = moving.mean(axis=0), ref_ca.mean(axis=0)
    left, _, right = np.linalg.svd((moving - a).T @ (ref_ca - b))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(left @ right)
    rotation = left @ correction @ right
    ligand_aligned = (ligand.positions - a) @ rotation + b
    rmsd = np.sqrt(np.mean(np.sum((ligand_aligned - ref_ligand) ** 2, axis=1)))
    contacts = distance_array(ligand.positions, protein_heavy.positions, box=ts.dimensions)
    near = np.min(contacts, axis=1)
    residue_near = np.min(contacts, axis=0)
    for residue in protein_heavy.residues:
        local = np.isin(protein_heavy.indices, residue.atoms.indices)
        if np.any(residue_near[local] < 4.0):
            label = f"{residue.resname}{residue.resid}"
            residue_contacts[label] = residue_contacts.get(label, 0) + 1
    frames.append({
        "time_ps": round(float(ts.time), 3),
        "ligand_heavy_RMSD_after_protein_fit_A": round(float(rmsd), 3),
        "ligand_protein_min_A": round(float(near.min()), 3),
        "ligand_heavy_atoms_with_protein_within_4_A": int(np.sum(near < 4.0)),
    })

report = {
    "trajectory": trajectory,
    "frames": len(frames),
    "time_range_ps": [frames[0]["time_ps"], frames[-1]["time_ps"]],
    "ligand_RMSD_A_range": [
        min(x["ligand_heavy_RMSD_after_protein_fit_A"] for x in frames),
        max(x["ligand_heavy_RMSD_after_protein_fit_A"] for x in frames),
    ],
    "ligand_RMSD_A_final": frames[-1]["ligand_heavy_RMSD_after_protein_fit_A"],
    "minimum_ligand_protein_A": min(x["ligand_protein_min_A"] for x in frames),
    "heavy_atoms_within_4_A_range": [
        min(x["ligand_heavy_atoms_with_protein_within_4_A"] for x in frames),
        max(x["ligand_heavy_atoms_with_protein_within_4_A"] for x in frames),
    ],
    "protein_residue_contact_fraction_within_4_A": {
        key: round(value / len(frames), 3)
        for key, value in sorted(residue_contacts.items(), key=lambda item: (-item[1], item[0]))
    },
    "series": frames,
}
output = work / ("audit_" + Path(trajectory).stem + "_trajectory.json")
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: value for key, value in report.items() if key != "series"}, indent=2))
