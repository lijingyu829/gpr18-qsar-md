from pathlib import Path
from statistics import fmean, pstdev
import csv
import json
import re
import numpy as np

ROOT=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115')
N_LIPIDS=373
POSITIONS=(14,11,8,5)
N_ATOMS=N_LIPIDS*len(POSITIONS)*3
EXPECTED=('C114','H14R','H14S','C111','H11R','H11S','C18','H8R','H8S','C15','H5R','H5S')
rows=[]
summary={}
for rep in (1,2,3):
    path=ROOT/f'PA_CH_rep{rep}_last20_100ps.gro'
    all_frame_orders=[]
    all_lengths=[]
    with path.open() as handle:
        while True:
            title=handle.readline()
            if not title:
                break
            n=int(handle.readline())
            assert n==N_ATOMS,(path,n)
            xyz=np.empty((N_ATOMS,3),dtype=np.float64)
            for i in range(N_ATOMS):
                line=handle.readline()
                assert line[10:15].strip()==EXPECTED[i%12],(path,i,line[10:15])
                xyz[i]=[float(line[20:28]),float(line[28:36]),float(line[36:44])]
            box=np.array([float(x) for x in handle.readline().split()[:3]])
            t=float(re.search(r't=\s*([0-9.]+)',title).group(1))
            a=xyz.reshape(N_LIPIDS,4,3,3)
            d=a[:,:,1:,:]-a[:,:,0:1,:]
            d-=box*np.round(d/box)
            length=np.linalg.norm(d,axis=-1)
            p2=0.5*(3*(d[:,:,:,2]/length)**2-1)
            per_carbon=p2.mean(axis=(0,2))
            row=[rep,t,*[float(v) for v in per_carbon],float(per_carbon.mean())]
            rows.append(row)
            all_frame_orders.append(row)
            all_lengths.append(length.ravel())
    assert len(all_frame_orders)==201 and abs(all_frame_orders[0][1]-80000)<.001 and abs(all_frame_orders[-1][1]-100000)<.001
    bond_lengths=np.concatenate(all_lengths)
    frame_means=[row[-1] for row in all_frame_orders]
    first=[row[-1] for row in all_frame_orders if row[1]<=90000]
    last=[row[-1] for row in all_frame_orders if row[1]>=90000]
    summary[f'rep{rep}']={
        'frames':len(all_frame_orders),
        'P2_CH_by_carbon_80to100':{f'C{pos}':round(fmean(row[2+j] for row in all_frame_orders),5) for j,pos in enumerate(POSITIONS)},
        'P2_CH_four_position_mean_80to100':round(fmean(frame_means),5),
        'P2_CH_four_position_frame_sd':round(pstdev(frame_means),5),
        'P2_CH_80to90':round(fmean(first),5),
        'P2_CH_90to100':round(fmean(last),5),
        'CH_bond_length_min_max_nm':[round(float(bond_lengths.min()),4),round(float(bond_lengths.max()),4)],
        'CH_bond_length_outside_0p08to0p14_fraction':round(float(np.mean((bond_lengths<.08)|(bond_lengths>.14))),8),
    }
with (ROOT/'three_replicates_PA_CH_order_last20_100ps.csv').open('w',newline='') as handle:
    writer=csv.writer(handle)
    writer.writerow(['replicate','time_ps','P2_CH_C14','P2_CH_C11','P2_CH_C8','P2_CH_C5','P2_CH_four_position_mean'])
    writer.writerows(rows)
(ROOT/'three_replicates_PA_CH_order_last20_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False))
