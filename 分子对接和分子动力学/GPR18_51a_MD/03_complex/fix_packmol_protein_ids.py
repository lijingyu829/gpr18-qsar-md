"""Convert PACKMOL's hexadecimal protein identifiers to decimal for LEaP.

Only the first, TER-delimited protein block is changed. The packed coordinates,
ligand, lipid, solvent and ion records are preserved byte for byte.
"""

from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:3])
protein = True
count = 0
with source.open() as inp, target.open("w") as out:
    for line in inp:
        if protein and line.startswith("ATOM  "):
            atom = int(line[6:11], 16)
            residue = int(line[22:26], 16)
            assert atom <= 99999 and residue <= 9999
            line = line[:6] + f"{atom:5d}" + line[11:22] + f"{residue:4d}" + line[26:]
            count += 1
        elif line.startswith("TER") and protein:
            protein = False
        out.write(line)
assert count == 4608, count
print(f"Converted {count} protein atom records; all coordinates unchanged")
