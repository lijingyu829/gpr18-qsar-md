"""Check structural drift and key group separations after standard EM."""

from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree

work = Path(sys.argv[1])
final_name = sys.argv[2] if len(sys.argv) > 2 else "em_repaired.gro"


def read_gro(path):
    lines = path.read_text().splitlines()
    n = int(lines[1])
    atoms = lines[2:2 + n]
    xyz = np.array([[float(line[i:i + 8]) * 10 for i in (20, 28, 36)] for line in atoms])
    residues = [line[5:10].strip() for line in atoms]
    names = [line[10:15].strip() for line in atoms]
    box = [float(value) * 10 for value in lines[2 + n].split()]
    return xyz, residues, names, box


initial, residues, names, box_initial = read_gro(work / "GPR18_51a_POPC_CHL1_gmx.gro")
repaired, _, _, _ = read_gro(work / "soft_repaired.gro")
final, residues_final, names_final, box_final = read_gro(work / final_name)
assert initial.shape == repaired.shape == final.shape
assert residues == residues_final and names == names_final
ligand = np.array([i for i, res in enumerate(residues) if res == "UNL"])
assert len(ligand) == 56
protein_end = int(ligand.min())
protein_ca = np.array([i for i in range(protein_end) if names[i] == "CA"])
assert len(protein_ca) == 278


def fit(moving, target):
    a, b = moving.mean(axis=0), target.mean(axis=0)
    x, y = moving - a, target - b
    u, _, vt = np.linalg.svd(x.T @ y)
    corr = np.eye(3)
    corr[-1, -1] = np.linalg.det(u @ vt)
    rot = u @ corr @ vt
    return rot, a, b


rot, a, b = fit(final[protein_ca], initial[protein_ca])
aligned = (final - a) @ rot + b
heavy = np.array([not (name.startswith("H") or (name[:1].isdigit() and "H" in name)) for name in names])
ligand_heavy = ligand[heavy[ligand]]
protein_heavy = np.array([i for i in range(protein_end) if heavy[i]])
lipid_heavy = np.array([i for i, res in enumerate(residues) if res in ("PA", "PC", "OL", "CHL") and heavy[i]])


def rmsd(indexes):
    return float(np.sqrt(np.mean(np.sum((aligned[indexes] - initial[indexes]) ** 2, axis=1))))


def contact(group_a, group_b):
    near, _ = cKDTree(final[group_b]).query(final[group_a], k=1)
    return {"minimum_A": float(near.min()), "atoms_with_neighbor_under_2_A": int(np.sum(near < 2.0))}


report = {"stage": final_name, "atoms": len(initial), "box_initial_A": box_initial, "box_final_A": box_final,
          "protein_CA_RMSD_after_fit_A": rmsd(protein_ca),
          "ligand_heavy_RMSD_after_protein_fit_A": rmsd(ligand_heavy),
          "ligand_heavy_max_displacement_after_protein_fit_A": float(np.linalg.norm(aligned[ligand_heavy] - initial[ligand_heavy], axis=1).max()),
          "protein_heavy_RMSD_after_fit_A": rmsd(protein_heavy),
          "ligand_protein_final": contact(ligand_heavy, protein_heavy),
          "ligand_lipid_final": contact(ligand_heavy, lipid_heavy),
          "protein_lipid_final": contact(protein_heavy, lipid_heavy),
          "total_soft_repair_median_displacement_A": float(np.median(np.linalg.norm(repaired - initial, axis=1))),
          "total_full_EM_median_displacement_A": float(np.median(np.linalg.norm(final - repaired, axis=1)))}
(work / ("audit_" + final_name.replace(".gro", ".json"))).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
