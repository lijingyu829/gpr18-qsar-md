from pathlib import Path
import csv,json
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/mnt/d/24321/QSAR/分子对接')
out=root/'GPR18_51_control/04_analysis'
A=root/'GPR18_51a_MD/04_gromacs/selected_apl115'
control=np.genfromtxt(out/'51_100ns_100ps_metrics.csv',delimiter=',',names=True)
def read_xvg(path):return np.loadtxt(path,comments=('#','@'))
series={'51':{'t':control['time_ns'],'protein':control['protein_CA_RMSD_A'],'ligand':control['ligand_receptor_fit_RMSD_A'],'contacts':control['heavy_contact_pairs_4A']}}
for i,folder in [(1,A),(2,A/'rep2_60ns'),(3,A/'rep3_100ns')]:
    stem=f'production_rep{i}_100ns'
    d={}
    for metric,suffix,mult in [('protein','protein_CA_rmsd',10),('ligand','ligand_receptor_fit_rmsd',10),('contacts','ligand_protein_heavy_contacts_4A',1)]:
        arr=read_xvg(folder/(stem+'_'+suffix+'.xvg'))
        # Native 51a analyses have 10-ps spacing; sample the same 100-ps grid as 51.
        arr=arr[::10]
        assert len(arr)==1001,(i,metric,len(arr))
        d['t']=arr[:,0];d[metric]=arr[:,1]*mult
    series[f'51a_rep{i}']=d
summary={}
for name,d in series.items():
    t=d['t'];late=t>=79.999;early=t<=20.001
    summary[name]={'frames_100ps':len(t),'late_80to100':{k+'_mean':float(np.mean(d[k][late])) for k in ('protein','ligand','contacts')},'late_contact_min':int(np.min(d['contacts'][late])),'late_zero_contact_frames':int(np.count_nonzero(d['contacts'][late]==0)),'early_0to20_contact_mean':float(np.mean(d['contacts'][early])),'late_80to90_contact_mean':float(np.mean(d['contacts'][(t>=80)&(t<90)])),'late_90to100_contact_mean':float(np.mean(d['contacts'][t>=90]))}
(out/'matched_51_vs_51a_100ps_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Tabulate 51 and 51a occupancy for selected shared residues.
occ51={int(r['residue_number']):float(r['occupancy_80to100']) for r in csv.DictReader((out/'51_residue_contacts_80to100ns_100ps.csv').open())}
occA={int(r['residue_number']):r for r in csv.DictReader((A/'three_replicates_residue_contact_100ps.csv').open())}
key=[60,63,64,83,87,156,157,173,230,245,254,257,258]
with (out/'matched_residue_occupancy_80to100.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['residue_number','residue_name','51','51a_rep1','51a_rep2','51a_rep3'])
    for n in key:
        r=occA[n];w.writerow([n,r['residue_name'],occ51[n]]+[r[f'rep{i}_80to100_occupancy'] for i in (1,2,3)])
def plot_traces(names,filename,title):
    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for name in names:
        d=series[name]
        for ax,key in zip(axes,('protein','ligand','contacts')):
            # One-ns rolling mean for readability, raw 100-ps data remain in source files.
            y=np.convolve(d[key],np.ones(11)/11,mode='same')
            ax.plot(d['t'][5:-5],y[5:-5],label=name,color=colors[name],lw=1.1)
    for ax,label in zip(axes,('Protein C-alpha RMSD (A)','Ligand RMSD after receptor fit (A)','Heavy atom contact pairs <4 A')):
        ax.set_ylabel(label);ax.axvspan(80,100,color='#eeeeee',zorder=-1);ax.grid(alpha=.2)
    axes[0].legend(ncol=len(names),fontsize=8)
    axes[0].set_title(title)
    axes[-1].set_xlabel('Production time (ns)');fig.tight_layout()
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'{filename}.{ext}',dpi=180)
    plt.close(fig)
colors={'51':'#202020','51a_rep1':'#0072B2','51a_rep2':'#D55E00','51a_rep3':'#009E73'}
plot_traces(('51a_rep1','51a_rep2','51a_rep3'),'51a_three_replicates_100ns_overall','51a: three independent 100 ns simulations')
plot_traces(('51','51a_rep2'),'51_vs_51a_100ns_comparison','51 vs 51a replicate 2: descriptive comparison')
print(json.dumps(summary,indent=2))
