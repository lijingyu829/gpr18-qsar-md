"""Create a neutral, UNL-named Amber library for the matched 51 control."""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'GPR18_51_neutral.acpype/GPR18_51_neutral_AC.lib'
TARGET = HERE / 'GPR18_51_neutral_AC_UNL_neutral.lib'
lines = SOURCE.read_text().splitlines()
start = next(i for i, line in enumerate(lines) if line.startswith('!entry.MOL.unit.atoms table')) + 1
end = next(i for i in range(start, len(lines)) if lines[i].startswith('!entry.'))
rows = [line.split() for line in lines[start:end]]
assert len(rows) == 56 and rows[-1][0] == '"H23"'
original_sum = sum(float(row[-1]) for row in rows)
assert abs(original_sum) < 0.01
old_final = float(rows[-1][-1])
rows[-1][-1] = f'{old_final-original_sum:.6f}'
lines[end-1] = ' ' + ' '.join(rows[-1])
corrected_sum = sum(float(row[-1]) for row in rows)
assert abs(corrected_sum) < 1e-8
new_text = '\n'.join(lines).replace('MOL', 'UNL') + '\n'
assert 'MOL' not in new_text and new_text.count('!entry.UNL.unit.') > 5
TARGET.write_text(new_text)
report = {'source': str(SOURCE), 'derived': str(TARGET), 'original_charge_e': original_sum,
          'corrected_charge_e': corrected_sum, 'adjusted_atom': 'H23',
          'old_atom_charge_e': old_final, 'new_atom_charge_e': float(rows[-1][-1]),
          'residue_name': 'UNL'}
(HERE/'amber_lib_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
