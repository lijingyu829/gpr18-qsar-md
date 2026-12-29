"""Remove the 0.000999 e charge rounding residue from ACPYPE's Amber LIB.

The unmodified ACPYPE output is retained alongside this derived library.
Only the final hydrogen charge is adjusted; atom types and bonded terms stay
identical. Amber LEaP must use the derived file for a neutral salt box.
"""

from pathlib import Path
import json

here = Path(__file__).resolve().parent
source = here / "GPR18_51a.acpype" / "GPR18_51a_AC.lib"
target = here / "GPR18_51a_AC_chargecorrected.lib"
lines = source.read_text().splitlines()
start = next(i for i, line in enumerate(lines) if line.startswith("!entry.UNL.unit.atoms table")) + 1
end = next(i for i in range(start, len(lines)) if lines[i].startswith("!entry."))
rows = [lines[i].split() for i in range(start, end)]
assert len(rows) == 56 and rows[-1][0] == '"H22"'
charge_sum = sum(float(row[-1]) for row in rows)
assert abs(charge_sum - 0.000999) < 1e-6
new_charge = float(rows[-1][-1]) - charge_sum
rows[-1][-1] = f"{new_charge:.6f}"
lines[end - 1] = " " + " ".join(rows[-1])
target.write_text("\n".join(lines) + "\n")
corrected_sum = sum(float(row[-1]) for row in rows)
assert abs(corrected_sum) < 1e-8
report = {"source_library": str(source), "derived_library": str(target),
          "original_charge_e": charge_sum, "corrected_charge_e": corrected_sum,
          "adjusted_atom": "H22", "old_H22_charge_e": 0.133000,
          "new_H22_charge_e": new_charge}
(here / "charge_rounding_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
