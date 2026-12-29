"""Add receptor/51a heavy-atom restraints to the ParmEd GROMACS topology."""

from pathlib import Path
import json
import sys

work = Path(sys.argv[1])
source = work / "GPR18_51a_POPC_CHL1_gmx.top"
lines = source.read_text().splitlines()
molecules = [i for i, line in enumerate(lines) if line.strip() == "[ moleculetype ]"]
assert len(molecules) >= 4
names = []
for start in molecules:
    j = start + 1
    while lines[j].strip().startswith(";") or not lines[j].strip():
        j += 1
    names.append(lines[j].split()[0])
assert names[:2] == ["system1", "UNL"], names[:2]

include_at = {}
counts = {}
for molno, label in enumerate(("protein", "ligand")):
    start, end = molecules[molno], molecules[molno + 1]
    atoms_header = next(i for i in range(start, end) if lines[i].strip() == "[ atoms ]")
    atom_rows = []
    for i in range(atoms_header + 1, end):
        line = lines[i].strip()
        if line.startswith("["):
            break
        if line and not line.startswith(";"):
            fields = line.split(";")[0].split()
            if len(fields) >= 8:
                atom_rows.append(fields)
    expected = 4610 if label == "protein" else 56
    assert len(atom_rows) == expected, (label, len(atom_rows))
    heavy = [int(row[0]) for row in atom_rows if float(row[7]) > 1.5]
    counts[label] = {"atoms": len(atom_rows), "restrained_heavy_atoms": len(heavy)}
    for strength, force in (("strong", 1000), ("weak", 100)):
        name = f"posre_{label}_{strength}.itp"
        content = ["[ position_restraints ]", "; ai  funct  fcx  fcy  fcz"]
        content += [f"{index:7d}  1  {force:6d}  {force:6d}  {force:6d}" for index in heavy]
        (work / name).write_text("\n".join(content) + "\n")
    include_at[end] = "\n".join([
        "#ifdef POSRES_STRONG", f"#include \"posre_{label}_strong.itp\"", "#endif",
        "#ifdef POSRES_WEAK", f"#include \"posre_{label}_weak.itp\"", "#endif", ""])

out = []
for i, line in enumerate(lines):
    if i in include_at:
        out.append(include_at[i])
    out.append(line)
target = work / "GPR18_51a_POPC_CHL1_equil.top"
target.write_text("\n".join(out) + "\n")
report = {"source_topology": str(source), "equilibration_topology": str(target),
          "molecule_types": names, "restraints": counts,
          "strong_kJ_mol_nm2": 1000, "weak_kJ_mol_nm2": 100}
(work / "restraint_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
