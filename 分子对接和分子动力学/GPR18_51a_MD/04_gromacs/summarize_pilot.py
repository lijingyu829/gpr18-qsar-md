"""Summarize the 10 ns pilot's GROMACS energy and ligand audit by time block."""

import json
import sys
from pathlib import Path

import numpy as np


work = Path(sys.argv[1])
energy = np.loadtxt(work / "production_pilot_10ns_energy.xvg", comments=("#", "@"))
trajectory = json.loads((work / "audit_production_pilot_10ns_trajectory.json").read_text())
assert energy.shape[1] == 8
assert energy[0, 0] == 0 and energy[-1, 0] == 10000

names = ["temperature_K", "pressure_bar", "box_x_nm", "box_y_nm", "box_z_nm", "volume_nm3", "density_kg_m3"]


def summarize_energy(start, end):
    block = energy[(energy[:, 0] >= start) & (energy[:, 0] <= end)]
    means = {name: round(float(block[:, i + 1].mean()), 5) for i, name in enumerate(names)}
    for i, name in ((3, "box_x_drift_nm"), (4, "box_y_drift_nm")):
        means[name] = round(float(np.polyfit(block[:, 0], block[:, i], 1)[0] * (end - start)), 5)
    return means


def summarize_ligand(start, end):
    block = [f for f in trajectory["series"] if start <= f["time_ps"] <= end]
    return {
        "rmsd_mean_A": round(float(np.mean([f["ligand_heavy_RMSD_after_protein_fit_A"] for f in block])), 3),
        "rmsd_max_A": max(f["ligand_heavy_RMSD_after_protein_fit_A"] for f in block),
        "contacts_mean_heavy_atoms_4A": round(float(np.mean([f["ligand_heavy_atoms_with_protein_within_4_A"] for f in block])), 2),
        "contacts_min_heavy_atoms_4A": min(f["ligand_heavy_atoms_with_protein_within_4_A"] for f in block),
    }


blocks = [(i, i + 1000) for i in range(0, 10000, 1000)] + [(8000, 10000), (5000, 10000)]
report = {f"{start}-{end}_ps": {**summarize_energy(start, end), **summarize_ligand(start, end)} for start, end in blocks}
(work / "audit_production_pilot_10ns_blocks.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
