"""Find severe inter-molecular overlaps in a PACKMOL PDB snapshot."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial import cKDTree

path = Path(sys.argv[1])
coords, labels, molecules = [], [], []
mol = 0
for line in path.open(errors="replace"):
    if line.startswith("TER"):
        mol += 1
    elif line.startswith(("ATOM  ", "HETATM")):
        try:
            xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
        except ValueError:
            continue
        coords.append(xyz)
        molecules.append(mol)
        labels.append(line[:26].strip())
coords = np.asarray(coords)
molecules = np.asarray(molecules)
pairs = cKDTree(coords).query_pairs(1.0, output_type="ndarray")
pairs = pairs[molecules[pairs[:, 0]] != molecules[pairs[:, 1]]]
dist = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
order = np.argsort(dist)
report = {"input": str(path), "atoms": len(coords), "molecules": int(mol),
          "intermolecular_pairs_under_0p5_A": int(np.sum(dist < 0.5)),
          "intermolecular_pairs_under_1_A": len(pairs),
          "closest_pairs": [{"distance_A": round(float(dist[k]), 3),
                             "first": labels[pairs[k, 0]], "second": labels[pairs[k, 1]]}
                            for k in order[:12]]}
print(json.dumps(report, indent=2))
