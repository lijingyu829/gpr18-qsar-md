from pathlib import Path
import csv,json
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis')
ref=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/post_analysis')
def rows(p):return list(csv.DictReader(p.open()))
cl=rows(out/'51_pose_clusters_80to100.csv');hb=rows(out/'51_hbond_frames_80to100.csv');mem=rows(out/'51_local_membrane_P31_80to100.csv');r51=rows(out/'51_protein_CA_RMSF_80to100.csv');ra=rows(ref/'protein_CA_RMSF_last20.csv')
fig,ax=plt.subplots(2,2,figsize=(11,7))
t=np.array([float(x['time_ns']) for x in cl]);lab=np.array([int(x['global_CA_cluster_2A']) for x in cl]);ax[0,0].scatter(t,lab,s=9,c=np.where(lab==2,'#0072B2','#D55E00'));ax[0,0].set(ylim=(.5,2.5),yticks=[1,2],ylabel='Pose cluster (2 A)',xlabel='Time (ns)');ax[0,0].set_title('51 ligand pose, 80–100 ns')
h=np.array([int(x['count']) for x in hb]);ax[0,1].plot(t,h,lw=1,color='#009E73');ax[0,1].set(ylabel='Geometric H-bond count',xlabel='Time (ns)');ax[0,1].set_title('51 protein–ligand H-bonds')
r=np.array([int(x['resid']) for x in r51]);v=np.array([float(x['RMSF_A']) for x in r51]);av=np.array([float(x['rep2_RMSF_A']) for x in ra]);ax[1,0].plot(r,v,label='51',lw=1,color='#222222');ax[1,0].plot(r,av,label='51a replicate 2',lw=1,color='#D55E00');ax[1,0].legend(fontsize=8);ax[1,0].set(xlabel='GPR18 residue',ylabel='C-alpha RMSF (A)',title='Receptor mobility, 80–100 ns')
mi=np.array([float(x['inner_gap_nm']) for x in mem]);mo=np.array([float(x['outer_gap_nm']) for x in mem]);ax[1,1].plot(t,mi,label='51 inner 2.5–4 nm',color='#D55E00');ax[1,1].plot(t,mo,label='51 outer 4–5.5 nm',color='#009E73');ax[1,1].set(xlabel='Time (ns)',ylabel='P31 leaflet spacing (nm)',title='Local membrane headgroup spacing');ax[1,1].legend(fontsize=8)
for a in ax.flat:a.grid(alpha=.2)
fig.tight_layout()
for ext in ('png','pdf','svg'):
    fig.savefig(out/f'51_supplementary_80to100ns.{ext}',dpi=180)
