"""Measure bilayer area and POPC phosphorus leaflet separation from GRO."""

from pathlib import Path
import json
import sys
import numpy as np

gro = Path(sys.argv[1])
lines = gro.read_text().splitlines()
n = int(lines[1])
atoms = lines[2:2 + n]
box_nm = [float(v) for v in lines[2 + n].split()[:3]]
phosphorus = np.array([[float(line[i:i + 8]) for i in (20, 28, 36)]
                       for line in atoms if line[5:10].strip() == "PC" and line[10:15].strip() == "P31"])
assert len(phosphorus) == 373
mid = box_nm[2] / 2
lower = phosphorus[phosphorus[:, 2] < mid, 2]
upper = phosphorus[phosphorus[:, 2] >= mid, 2]
assert min(len(lower), len(upper)) >= 180
report = {"file": str(gro), "atoms": n, "box_nm": box_nm,
          "bilayer_xy_area_nm2": box_nm[0] * box_nm[1],
          "nominal_area_per_total_lipid_A2": box_nm[0] * box_nm[1] * 100 / ((373 + 42) / 2),
          "POPC_P31_counts": {"lower": len(lower), "upper": len(upper)},
          "POPC_P31_mean_z_nm": {"lower": float(lower.mean()), "upper": float(upper.mean())},
          "POPC_P31_leaflet_separation_nm": float(upper.mean() - lower.mean()),
          "POPC_P31_z_std_nm": {"lower": float(lower.std()), "upper": float(upper.std())}}
print(json.dumps(report, indent=2))
