import MDAnalysis as mda,numpy as np
p='/home/qsargpu/gpr18_51_control/'
u=mda.Universe(p+'production_51_100ns.tpr',p+'production_51_100ns.xtc');lig=u.select_atoms('resname UNL');b=np.array([(a.index,c.index) for a,c in lig.bonds]);best=(0,None)
for ts in u.trajectory[8000::10]:
 box=ts.dimensions[:3];v=u.atoms.positions[b[:,0]]-u.atoms.positions[b[:,1]];v-=box*np.rint(v/box);d=np.linalg.norm(v,axis=1);i=np.argmax(d)
 if d[i]>best[0]:best=(float(d[i]),(ts.time/1000,u.atoms[b[i,0]].name,u.atoms[b[i,1]].name))
print(best)
