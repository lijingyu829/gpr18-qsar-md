from pathlib import Path
import csv, json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array

base=Path('/home/qsargpu/gpr18_51_control')
project=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis')
project.mkdir(exist_ok=True)
u=mda.Universe(str(base/'GPR18_51_POPC_CHL1_gmx.gro'),str(base/'production_51_100ns.xtc'))
ca=u.select_atoms('protein and name CA')
prot=u.select_atoms('protein and not name H*')
lig=u.select_atoms('resname UNL and not name H*')
assert len(ca)==278 and len(lig)==33
refca=None;reflig=None
rows=[];occ=np.zeros(len(prot.residues),dtype=int)
prot_resindex=prot.resindices
for ts in u.trajectory[::10]:
    if refca is None:
        refca=ca.positions.copy();reflig=lig.positions.copy()
    xyz=ca.positions.copy();a=xyz.mean(0);b=refca.mean(0)
    left,_,right=np.linalg.svd((xyz-a).T@(refca-b));corr=np.eye(3);corr[2,2]=np.linalg.det(left@right)
    rot=left@corr@right
    aligned_ca=(xyz-a)@rot+b
    aligned_lig=(lig.positions-a)@rot+b
    protein_rmsd=np.sqrt(np.mean(np.sum((aligned_ca-refca)**2,axis=1)))
    ligand_rmsd=np.sqrt(np.mean(np.sum((aligned_lig-reflig)**2,axis=1)))
    d=distance_array(lig.positions,prot.positions,box=ts.dimensions)
    hits=d<4.0
    touched=np.bincount(prot_resindex[np.any(hits,axis=0)],minlength=len(prot.residues))>0
    if ts.time>=80000-1:occ+=touched
    rows.append((ts.time/1000,protein_rmsd,ligand_rmsd,int(hits.sum()),float(d.min()),int(np.count_nonzero(d.min(axis=1)<4))))
with (project/'51_100ns_100ps_metrics.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['time_ns','protein_CA_RMSD_A','ligand_receptor_fit_RMSD_A','heavy_contact_pairs_4A','min_heavy_distance_A','ligand_heavy_atoms_contacting_4A']);w.writerows(rows)
late=np.array([x for x in rows if x[0]>=80-1e-6]);early=np.array([x for x in rows if x[0]<=20+1e-6])
assert len(rows)==1001 and len(late)==201 and abs(rows[-1][0]-100)<.02
with (project/'51_residue_contacts_80to100ns_100ps.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['residue_number','residue_name','occupancy_80to100'])
    for res,count in zip(prot.residues,occ):w.writerow([res.resid,res.resname,count/len(late)])
result={'frames':len(rows),'last_time_ns':rows[-1][0],'sampling_ps':100,'late_80to100':{'protein_CA_RMSD_A_mean':float(late[:,1].mean()),'ligand_fit_RMSD_A_mean':float(late[:,2].mean()),'contact_pairs_4A_mean':float(late[:,3].mean()),'contact_pairs_4A_min':int(late[:,3].min()),'zero_contact_frames':int(np.count_nonzero(late[:,3]==0)),'min_distance_A_range':[float(late[:,4].min()),float(late[:,4].max())],'ligand_heavy_atoms_contacting_4A_mean':float(late[:,5].mean())},'early_0to20':{'ligand_fit_RMSD_A_mean':float(early[:,2].mean()),'contact_pairs_4A_mean':float(early[:,3].mean())},'residue_contacts_80to100':{f'{r.resname}{r.resid}':round(float(c/len(late)),4) for r,c in zip(prot.residues,occ) if c/len(late)>=.5}}
(project/'51_100ns_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
