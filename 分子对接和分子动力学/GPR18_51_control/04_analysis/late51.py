from pathlib import Path
import csv,json,re
import numpy as np
out=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis')
rows=list(csv.DictReader((out/'51_100ns_100ps_metrics.csv').open()))
windows={}
for lo,hi in ((0,20),(60,80),(80,90),(90,100)):
    rs=[r for r in rows if lo<=float(r['time_ns'])<(hi if hi<100 else 100.001)]
    windows[f'{lo}-{hi}ns']={k:float(np.mean([float(r[k]) for r in rs])) for k in ['protein_CA_RMSD_A','ligand_receptor_fit_RMSD_A','heavy_contact_pairs_4A','min_heavy_distance_A']}
p=Path('/home/qsargpu/gpr18_51_control/production_51_100ns_qc_energy.xvg')
names=re.findall(r'^@ s\d+ legend "([^"]+)"',p.read_text(),re.M)
x=np.loadtxt(p,comments=('#','@'))
terms={name:x[:,i+1] for i,name in enumerate(names)}
area=terms['Box-X']*terms['Box-Y'];t=x[:,0]/1000
for lo,hi in ((0,20),(80,90),(90,100)):
    mask=(t>=lo)&(t<(hi if hi<100 else 100.001))
    windows[f'{lo}-{hi}ns']['box_area_nm2']=float(area[mask].mean())
    windows[f'{lo}-{hi}ns']['temperature_K']=float(terms['Temperature'][mask].mean())
    windows[f'{lo}-{hi}ns']['density_kg_m3']=float(terms['Density'][mask].mean())
(out/'51_window_trends.json').write_text(json.dumps(windows,indent=2)+'\n')
print(json.dumps(windows,indent=2))
