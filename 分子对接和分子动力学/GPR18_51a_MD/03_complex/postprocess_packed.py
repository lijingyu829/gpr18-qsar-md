"""Convert packed membrane names to Lipid21 and check ring piercing.

Run in the Linux build directory after PACKMOL finishes. Keep the raw packed
PDB so the conversion and any lipid removals are auditable.
"""

from pathlib import Path
import json
import shutil
from packmol_memgen.main import charmmlipid2amber, find_piercing_lipids, remove_piercing_lipids
import packmol_memgen

work = Path.cwd()
raw = work / "GPR18_51a_POPC_CHL1.pdb"
amber = work / "GPR18_51a_POPC_CHL1_amber.pdb"
assert raw.exists() and raw.stat().st_size > 1_000_000
csv = Path(packmol_memgen.__file__).parent / "lib" / "charmmlipid2amber" / "charmmlipid2amber.csv"
charmmlipid2amber(str(raw), str(amber), str(csv))
piercing = find_piercing_lipids(str(amber), verbose=True, hexadecimal_indices=True)
final = amber
if piercing:
    final = work / "GPR18_51a_POPC_CHL1_amber_noclash.pdb"
    remove_piercing_lipids(str(amber), piercing, outfile=str(final), verbose=True, hexadecimal_indices=True)
ready = work / "GPR18_51a_POPC_CHL1_ready.pdb"
shutil.copy2(final, ready)
result = {"raw": str(raw), "amber": str(amber), "piercing_lipids": list(map(str, piercing)),
          "final": str(final), "topology_input": str(ready), "final_size_bytes": final.stat().st_size}
(work / "postprocess_result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
