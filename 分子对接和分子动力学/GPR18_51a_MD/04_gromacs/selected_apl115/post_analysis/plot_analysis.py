from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT/'summary.json').read_text())
colors = ['#0072B2', '#E69F00', '#009E73']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'svg.fonttype':'none','figure.constrained_layout.use':True})

def read_csv(name):
    with (ROOT/name).open() as h: return list(csv.DictReader(h))

fig, ax = plt.subplots(2,2,figsize=(11,8))
matrix = np.array([[summary['pose_pairwise_median_RMSD_A'][f'rep{min(i,j)}_rep{max(i,j)}']
                    for j in (1,2,3)] for i in (1,2,3)])
heat = ax[0,0].imshow(matrix,cmap='Blues',vmin=0,vmax=max(5,matrix.max()),aspect='auto')
for i in range(3):
    for j in range(3): ax[0,0].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]>3 else 'black')
ax[0,0].set_xticks(range(3),['Rep. 1','Rep. 2','Rep. 3'])
ax[0,0].set_yticks(range(3),['Rep. 1','Rep. 2','Rep. 3'])
ax[0,0].set_title('Median pairwise 51a pose RMSD (Å)')
fig.colorbar(heat,ax=ax[0,0],shrink=.75,label='Å')

hframes=read_csv('hbond_frames.csv')
resnames={int(r['resid']):r['resname'] for r in read_csv('protein_CA_RMSF_last20.csv')}
all_resids=[]
for row in hframes:
    all_resids.extend(int(x) for x in row['protein_residues'].split(';') if x)
from collections import Counter
ranking=[r for r,n in Counter(all_resids).most_common(9)]
occ=np.zeros((len(ranking),3))
for col in range(3):
    group=[r for r in hframes if int(r['replicate'])==col+1]
    assert len(group)==201
    for row,rid in enumerate(ranking):
        occ[row,col]=sum(str(rid) in r['protein_residues'].split(';') for r in group)/201*100
hm=ax[0,1].imshow(occ,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
ax[0,1].set_xticks(range(3),['Rep. 1','Rep. 2','Rep. 3'])
ax[0,1].set_yticks(range(len(ranking)),[f'{resnames[r]}{r}' for r in ranking])
ax[0,1].set_title('Protein–51a H-bond occupancy (%)')
for i in range(len(ranking)):
    for j in range(3): ax[0,1].text(j,i,f'{occ[i,j]:.0f}',ha='center',va='center',color='white' if occ[i,j]>65 else 'black',fontsize=8)
fig.colorbar(hm,ax=ax[0,1],shrink=.75,label='% of 201 frames')

rmsf=read_csv('protein_CA_RMSF_last20.csv')
resid=np.array([int(r['resid']) for r in rmsf])
for col in range(3):
    vals=np.array([float(r[f'rep{col+1}_RMSF_A']) for r in rmsf])
    ax[1,0].plot(resid,vals,color=colors[col],lw=1.05,label=f'Rep. {col+1}')
for site in (83,156,173,230,254):
    ax[1,0].axvline(site,color='#cccccc',lw=.55,zorder=0)
ax[1,0].set_xlim(1,278)
ax[1,0].set_xlabel('GPR18 residue number')
ax[1,0].set_ylabel('Cα RMSF (Å)')
ax[1,0].set_title('Receptor flexibility, 80–100 ns')
ax[1,0].legend(frameon=False,ncol=3)
ax[1,0].grid(color='#dddddd',lw=.45)

mem=read_csv('local_membrane_P31.csv')
for col in range(3):
    group=[r for r in mem if int(r['replicate'])==col+1]
    times=np.array([float(r['time_ns']) for r in group])
    inside=np.array([float(r['inner_2p5to4_nm_gap_nm']) for r in group])
    outside=np.array([float(r['outer_4to5p5_nm_gap_nm']) for r in group])
    diff=inside-outside
    smoothed=np.convolve(diff,np.ones(11)/11,mode='valid')
    ax[1,1].plot(times[5:-5],smoothed,color=colors[col],lw=1.4,label=f'Rep. {col+1}: {diff.mean():+.3f} nm')
ax[1,1].axhline(0,color='#777777',lw=.6)
ax[1,1].set_xlim(80,100)
ax[1,1].set_xlabel('Time (ns)')
ax[1,1].set_ylabel('Near minus outer P31 spacing (nm)')
ax[1,1].set_title('Local membrane headgroup spacing, 1 ns smoothing')
ax[1,1].legend(frameon=False)
ax[1,1].grid(color='#dddddd',lw=.45)
fig.suptitle('GPR18–51a: additional 80–100 ns analyses',fontsize=13)
for ext in ('png','pdf','svg'):
    fig.savefig(ROOT/f'Fig4_51a_late_window_analysis.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig)
print('Saved Fig4_51a_late_window_analysis in PNG/PDF/SVG')

# Paper-comparison metrics. SASA uses only protein atoms as the surface, so
# membrane and ligand occlusion are absent; label this explicitly.
fig,axes=plt.subplots(1,2,figsize=(10.5,3.7))
metric_summary={}
for rep in (1,2,3):
    metric_summary[f'rep{rep}']={}
    for ax,stem,key,label in [
        (axes[0],'protein_rg','Rg_nm','Protein mass-weighted Rg (nm)'),
        (axes[1],'protein_sasa','isolated_protein_SASA_nm2','Isolated-protein SASA (nm²)'),
    ]:
        data=np.loadtxt(ROOT/f'{stem}_rep{rep}_last20_100ps.xvg')
        assert data.shape[0]==201 and abs(data[0,0]-80000)<.01 and abs(data[-1,0]-100000)<.01
        metric_summary[f'rep{rep}'][key]={'mean':round(float(data[:,1].mean()),4),
                                            'frame_sd':round(float(data[:,1].std(ddof=1)),4)}
        ax.plot(data[:,0]/1000,data[:,1],color=colors[rep-1],lw=1.15,
                label=f'Rep. {rep}: {data[:,1].mean():.2f}')
        ax.set_xlim(80,100);ax.set_xlabel('Time (ns)');ax.set_ylabel(label)
        ax.grid(color='#dddddd',lw=.45)
for ax,title in zip(axes,['Protein radius of gyration','Protein-only geometric SASA']):
    ax.set_title(title);ax.legend(frameon=False)
fig.suptitle('GPR18–51a: global protein descriptors, 80–100 ns',fontsize=13)
for ext in ('png','pdf','svg'):
    fig.savefig(ROOT/f'Fig5_51a_Rg_SASA.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
plt.close(fig)
(ROOT/'reference_metrics_summary.json').write_text(json.dumps({
    'window_ns':[80,100], 'sample_interval_ps':100, 'frames_per_replicate':201,
    'protein_Rg':'GROMACS gmx gyrate, Protein selection, mass weighting',
    'protein_SASA':'GROMACS gmx sasa, Protein surface and Protein output, 0.14 nm probe, 24 dots per sphere; excludes ligand and lipid atoms from occlusion, so it is not aqueous exposure in the bilayer',
    'replicates':metric_summary},indent=2))
print('Saved Fig5_51a_Rg_SASA in PNG/PDF/SVG and reference_metrics_summary.json')
