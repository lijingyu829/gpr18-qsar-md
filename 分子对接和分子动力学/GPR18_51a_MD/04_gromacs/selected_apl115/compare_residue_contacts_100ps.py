from pathlib import Path
import csv
import json
import numpy as np

root = Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115')
paths = [root/'rep1_residue_100ps.xvg', root/'rep2_60ns/rep2_residue_100ps.xvg', root/'rep3_100ns/rep3_residue_100ps.xvg']
residues = []
seen = set()
with (root/'production_rep1_100ns.gro').open() as handle:
    next(handle)
    next(handle)
    for line in handle:
        key = (int(line[:5]), line[5:10].strip())
        if key[1] == 'UNL':
            break
        if key not in seen:
            seen.add(key)
            residues.append(key)
assert len(residues) == 278
full = []
last = []
for path in paths:
    data = np.loadtxt(path, comments=('#','@'))
    assert data.shape == (1001, 279), (path, data.shape)
    assert np.allclose(data[:,0], np.arange(1001)*100), path
    full.append((data[:,1:] < 0.4).mean(axis=0))
    last.append((data[data[:,0]>=80000,1:] < 0.4).mean(axis=0))
full = np.array(full)
last = np.array(last)
with (root/'three_replicates_residue_contact_100ps.csv').open('w',newline='') as handle:
    writer=csv.writer(handle)
    writer.writerow(['residue_number','residue_name','rep1_full_occupancy','rep2_full_occupancy','rep3_full_occupancy','rep1_80to100_occupancy','rep2_80to100_occupancy','rep3_80to100_occupancy'])
    for i,(num,name) in enumerate(residues):
        writer.writerow([num,name,*[f'{v:.6f}' for v in full[:,i]],*[f'{v:.6f}' for v in last[:,i]]])
summary={'frames_per_repeat':1001,'sample_interval_ps':100,'contact_threshold_nm':0.4,'top_last20':{},'key_last20':{},'common_last20_ge50pct':[],'jaccard_last20_ge50pct':{}}
for rep in range(3):
    summary['top_last20'][f'rep{rep+1}']=[{'residue':f'{residues[i][1]}{residues[i][0]}','occupancy':round(float(last[rep,i]),4)} for i in np.argsort(last[rep])[-15:][::-1]]
for i in [83,156,173,230]:
    summary['key_last20'][f'{residues[i-1][1]}{i}']=[round(float(x),4) for x in last[:,i-1]]
for i in range(278):
    if np.all(last[:,i]>=0.5):
        summary['common_last20_ge50pct'].append({'residue':f'{residues[i][1]}{residues[i][0]}','occupancy':[round(float(x),4) for x in last[:,i]]})
for i in range(3):
    for j in range(i+1,3):
        a=set(np.where(last[i]>=0.5)[0]); b=set(np.where(last[j]>=0.5)[0])
        summary['jaccard_last20_ge50pct'][f'rep{i+1}_rep{j+1}']=round(len(a&b)/len(a|b),4) if a|b else None
(root/'three_replicates_residue_contact_100ps_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,ensure_ascii=False))
