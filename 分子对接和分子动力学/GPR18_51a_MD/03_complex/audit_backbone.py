"""Locate abnormal peptide C-N distances across receptor preparation steps."""

from pathlib import Path
import json
import sys
import numpy as np

paths = [Path(arg) for arg in sys.argv[1:]]
reports = []
for path in paths:
    residues = {}
    protein_lines = []
    for line in path.open(errors="replace"):
        if line.startswith("TER") and protein_lines:
            break
        if line.startswith("ATOM  "):
            protein_lines.append(line)
    hexadecimal = any(any(char in "ABCDEFabcdef" for char in line[22:26]) for line in protein_lines)
    for line in protein_lines:
        if not line.startswith("ATOM  "):
            continue
        name = line[12:16].strip()
        res = line[17:20].strip()
        if res in ("POP", "CHL", "TIP", "PA", "PC", "OL", "WAT") or name not in ("C", "N"):
            continue
        # The receptor alone is the first block, before its TER record.
        try:
            number = int(line[22:26], 16 if hexadecimal else 10)
            xyz = np.array([float(line[i:i + 8]) for i in (30, 38, 46)])
        except ValueError:
            continue
        residues.setdefault(number, {})[name] = xyz
    pairs = []
    for number in sorted(residues):
        if "C" in residues[number] and "N" in residues.get(number + 1, {}):
            d = float(np.linalg.norm(residues[number]["C"] - residues[number + 1]["N"]))
            pairs.append((number, number + 1, d))
    reports.append({"file": str(path), "hexadecimal_residue_indices": hexadecimal,
                    "adjacent_pairs": len(pairs),
                    "median_CN_A": float(np.median([p[2] for p in pairs])),
                    "pairs_over_2_A": [(i, j, round(d, 3)) for i, j, d in pairs if d > 2.0]})
print(json.dumps(reports, indent=2))
