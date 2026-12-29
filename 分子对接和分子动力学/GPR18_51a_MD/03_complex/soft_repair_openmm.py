"""Temporarily remove severe packing overlaps before standard force-field EM.

This is a coordinate repair only. It retains Amber bonded terms, replaces the
nonbonded force for this step with finite short-range repulsion, and gently
restrains heavy atoms. The output must pass ordinary GROMACS minimization with
the unmodified Amber/Lipid21/GAFF2 force field before it is used for MD.
"""

from pathlib import Path
import json
import numpy as np
import parmed as pmd
from openmm import app, unit
import openmm as mm

work = Path.cwd()
base = "GPR18_51a_POPC_CHL1_lipid"
top = app.AmberPrmtopFile(str(work / f"{base}.top"))
inp = app.AmberInpcrdFile(str(work / f"{base}.crd"))
system = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
assert system.getNumParticles() == 112193
for index in reversed(range(system.getNumForces())):
    if isinstance(system.getForce(index), mm.NonbondedForce):
        system.removeForce(index)

soft = mm.CustomNonbondedForce("0.5*k*step(r0-r)*(r0-r)^2")
soft.addGlobalParameter("k", 30000.0)  # kJ/mol/nm^2
soft.addGlobalParameter("r0", 0.20)  # nm; temporary minimum separation
for _ in range(system.getNumParticles()):
    soft.addParticle([])
bonds = [(b.atom1.index, b.atom2.index) for b in top.topology.bonds()]
soft.createExclusionsFromBonds(bonds, 3)
soft.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
soft.setCutoffDistance(0.32 * unit.nanometer)
system.addForce(soft)

positions_nm = np.asarray(inp.positions.value_in_unit(unit.nanometer))
rest = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
for param in ("k", "x0", "y0", "z0"):
    rest.addPerParticleParameter(param)
restraint_counts = {"receptor_ligand": 0, "lipid": 0}
for atom in top.topology.atoms():
    if atom.element is None or atom.element.symbol == "H":
        continue
    if atom.index < 4666:  # receptor + 51a, after LEaP adds two H atoms
        k = 1000.0
        restraint_counts["receptor_ligand"] += 1
    elif atom.residue.name in ("PA", "PC", "OL", "CHL"):
        k = 50.0
        restraint_counts["lipid"] += 1
    else:
        continue
    rest.addParticle(atom.index, [k, *positions_nm[atom.index]])
system.addForce(rest)

platform = mm.Platform.getPlatformByName("CPU")
integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
context = mm.Context(system, integrator, platform, {"Threads": "8"})
context.setPositions(inp.positions)
initial = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
assert np.isfinite(initial)
mm.LocalEnergyMinimizer.minimize(context, tolerance=100.0, maxIterations=300)
state = context.getState(getEnergy=True, getPositions=True)
final = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
assert np.isfinite(final) and final < initial
new_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
displacement_nm = np.linalg.norm(new_nm - positions_nm, axis=1)

structure = pmd.load_file(str(work / f"{base}.top"), str(work / f"{base}.crd"))
structure.coordinates = new_nm * 10.0  # ParmEd stores Angstrom
gro = work / "soft_repaired.gro"
structure.save(str(gro), overwrite=True)
report = {"method": "Temporary bonded + finite soft repulsion with coordinate restraints; full force field restored for subsequent GROMACS EM",
          "atoms": system.getNumParticles(), "bonds_exclusion_graph": len(bonds),
          "restraint_counts": restraint_counts, "soft_energy_initial_kJ_mol": initial,
          "soft_energy_final_kJ_mol": final,
          "median_displacement_A": float(np.median(displacement_nm) * 10),
          "max_displacement_A": float(displacement_nm.max() * 10),
          "receptor_ligand_max_displacement_A": float(displacement_nm[:4666].max() * 10),
          "output": str(gro)}
(work / "soft_repair_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
