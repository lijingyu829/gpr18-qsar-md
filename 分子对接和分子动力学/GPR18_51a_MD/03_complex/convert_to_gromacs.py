"""Convert the validated Amber membrane system to GROMACS with ParmEd."""

from pathlib import Path
import json
import parmed as pmd

work = Path.cwd()
name = "GPR18_51a_POPC_CHL1_lipid"
system = pmd.load_file(str(work / f"{name}.top"), str(work / f"{name}.crd"))
assert len(system.atoms) in (120677, 112193)
top = work / "GPR18_51a_POPC_CHL1_gmx.top"
gro = work / "GPR18_51a_POPC_CHL1_gmx.gro"
system.save(str(top), overwrite=True)
system.save(str(gro), overwrite=True)
report = {"amber_topology": str(work / f"{name}.top"),
          "amber_coordinates": str(work / f"{name}.crd"),
          "gromacs_topology": str(top), "gromacs_coordinates": str(gro),
          "atoms": len(system.atoms), "residues": len(system.residues),
          "formal_charge_from_topology_e": float(sum(atom.charge for atom in system.atoms))}
assert abs(report["formal_charge_from_topology_e"]) < 0.01
(work / "topology_conversion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
