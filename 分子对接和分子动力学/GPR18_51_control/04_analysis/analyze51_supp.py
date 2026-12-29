from pathlib import Path
import csv,json,importlib.util
from collections import Counter
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.mdamath import make_whole
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist,squareform
src=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/post_analysis/analyze_51a.py')
spec=importlib.util.spec_from_file_location('original_51a_methods',src);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=Path('/home/qsargpu/gpr18_51_control');out=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis')
u=mda.Universe(str(base/'production_51_100ns.tpr'),str(base/'production_51_100ns.xtc'))
assert len(u.trajectory)==10001
ca=u.select_atoms('protein and name CA');protein=u.select_atoms('protein');ligand=u.select_atoms('resname UNL');lh=u.select_atoms('resname UNL and not name H*');p31=u.select_atoms('resname PC and name P31')
assert len(ca)==278 and len(lh)==33 and len(p31)==373,(len(ca),len(lh),len(p31))
prot_d=m.bonded_hydrogen_pairs(protein);lig_d=m.bonded_hydrogen_pairs(ligand);prot_a=m.acceptor_indices(protein);lig_a=m.acceptor_indices(ligand)
assert prot_d and lig_d and len(prot_a) and len(lig_a)
u.trajectory[-1];make_whole(ligand,inplace=True);refca=ca.positions.copy();reflig=lh.positions.copy()
pocket=np.min(np.linalg.norm(refca[:,None,:]-reflig[None,:,:],axis=2),axis=1)<=15
assert pocket.sum()>=20
poses=[];localposes=[];cas=[];events=[];frame_rows=[];mem=[];maxb=[];frameids=[]
for ts in u.trajectory[8000::10]:
    assert abs(ts.time-ts.frame*10)<0.1
    make_whole(ligand,inplace=True)
    rot,a,b=m.fit_row(ca.positions,refca);poses.append((lh.positions-a)@rot+b);cas.append((ca.positions-a)@rot+b)
    rot,a,b=m.fit_row(ca.positions[pocket],refca[pocket]);localposes.append((lh.positions-a)@rot+b)
    box=ts.dimensions[:3].astype(float);pos=u.atoms.positions
    bonds=np.array([(x.index,y.index) for x,y in ligand.bonds]);bv=pos[bonds[:,0]]-pos[bonds[:,1]];bv-=box*np.rint(bv/box);maxb.append(float(np.linalg.norm(bv,axis=1).max()))
    hb=m.hbond_pairs(pos,box,prot_d,lig_a)+m.hbond_pairs(pos,box,lig_d,prot_a)
    here=set()
    for donor,h,acceptor,dist,angle in hb:
        atom=u.atoms[donor if donor<ligand.indices[0] else acceptor];here.add(atom.resid)
        events.append((ts.time/1000,atom.resid,atom.resname,atom.name,'protein_donor' if donor<ligand.indices[0] else 'ligand_donor',u.atoms[donor].name,u.atoms[h].name,u.atoms[acceptor].name,dist,angle))
    frame_rows.append((ts.time/1000,len(hb),';'.join(map(str,sorted(here)))))
    local=m.membrane_local(p31.positions,ca.select_atoms('resid 50:260').positions[:,:2].mean(0),box)
    mem.append((ts.time/1000,*local[0],*local[1]));frameids.append(ts.frame)
assert len(poses)==201
poses=np.array(poses);localposes=np.array(localposes);cas=np.array(cas)
rmsf=np.sqrt(((cas-cas.mean(0))**2).sum(2).mean(0))
def clusters(x):
    d=pdist(x.reshape(len(x),-1).astype(float))/np.sqrt(33);Z=linkage(d,method='average');labels=fcluster(Z,t=2,criterion='distance');D=squareform(d)
    groups=[]
    for lab,count in Counter(labels).most_common():
        ids=np.flatnonzero(labels==lab);medoid=ids[np.argmin(D[np.ix_(ids,ids)].mean(1))]
        groups.append({'cluster':int(lab),'frames':int(count),'fraction':float(count/len(x)),'medoid_frame':int(frameids[medoid]),'medoid_time_ns':float(frameids[medoid]*.01),'within_cluster_mean_RMSD_A':float(D[np.ix_(ids,ids)].mean())})
    return Z,labels,groups
Z,labels,groups=clusters(poses);LZ,llabels,lgroups=clusters(localposes)
for row in groups:
    u.trajectory[row['medoid_frame']];make_whole(ligand,inplace=True)
    u.select_atoms('protein or resname UNL').write(str(out/f'51_cluster_{row["cluster"]}_medoid_{row["medoid_time_ns"]:.1f}ns.pdb'))
def write(name,header,rows):
    with (out/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
write('51_hbond_events_80to100.csv',['time_ns','protein_resid','protein_resname','protein_atom','direction','donor','hydrogen','acceptor','DA_A','DHA_deg'],events)
write('51_hbond_frames_80to100.csv',['time_ns','count','protein_residues'],frame_rows)
write('51_local_membrane_P31_80to100.csv',['time_ns','inner_gap_nm','inner_upper_n','inner_lower_n','outer_gap_nm','outer_upper_n','outer_lower_n'],mem)
write('51_protein_CA_RMSF_80to100.csv',['resid','resname','RMSF_A'],[(a.resid,a.resname,v) for a,v in zip(ca,rmsf)])
write('51_pose_clusters_80to100.csv',['time_ns','frame','global_CA_cluster_2A','pocket_CA_cluster_2A'],[(f*.01,f,int(x),int(y)) for f,x,y in zip(frameids,labels,llabels)])
keys=(83,156,157,173,230,245,254,257)
valid=[r for r in mem if r[1] is not None and r[4] is not None]
summary={'frames':201,'window_ns':[80,100],'pose_cluster_cutoff_A':2,'clusters_at_1p5_2_2p5_3A':{str(c):int(len(set(fcluster(Z,t=c,criterion='distance')))) for c in (1.5,2,2.5,3)},'clusters':groups,'pocket_CA_count':int(pocket.sum()),'pocket_fit_clusters_at_2A':len(lgroups),'hbond_mean_per_frame':float(np.mean([r[1] for r in frame_rows])),'hbond_fraction_frames_any':float(np.mean([r[1]>0 for r in frame_rows])),'hbond_key_residue_frame_occupancy':{str(k):float(np.mean([str(k) in r[2].split(';') for r in frame_rows])) for k in keys},'rmsf_key_residues_A':{str(k):float(rmsf[k-1]) for k in keys},'local_membrane':{'valid_frames':len(valid),'inner_gap_nm':float(np.mean([r[1] for r in valid])),'outer_gap_nm':float(np.mean([r[4] for r in valid])),'inner_min_leaflet_count':int(min(min(r[2],r[3]) for r in valid)),'outer_min_leaflet_count':int(min(min(r[5],r[6]) for r in valid))},'ligand_max_bond_length_A':max(maxb),'hbond_definition':'N/O/S donor with bonded H; O acceptor or N acceptor with charge <= -0.3 and no bonded H; donor–acceptor <= 3.5 A; D-H-A >= 150 degrees; minimum-image PBC','caveat':'Geometric hydrogen bonds and headgroup spacing; one 51 replicate only.'}
(out/'51_supplementary_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
