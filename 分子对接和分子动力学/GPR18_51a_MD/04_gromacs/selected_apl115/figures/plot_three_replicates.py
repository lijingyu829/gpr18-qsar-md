from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
COLORS = ('#0072B2', '#E69F00', '#009E73')
LABELS = ('Replicate 1', 'Replicate 2', 'Replicate 3')
BASES = (ROOT, ROOT/'rep2_60ns', ROOT/'rep3_100ns')
PREF = ('production_rep1_100ns', 'production_rep2_100ns', 'production_rep3_100ns')

def read_xvg(path):
    rows=[]
    for line in path.read_text().splitlines():
        if line and line[0] not in '#@':
            rows.append([float(v) for v in line.split()])
    return np.asarray(rows, dtype=float)

def load_full(suffix):
    data=[read_xvg(base/f'{prefix}_{suffix}.xvg') for base,prefix in zip(BASES,PREF)]
    for arr in data:
        assert arr.shape[0]==10001 and abs(arr[0,0])<.001 and abs(arr[-1,0]-100)<.001
    return data

def save(fig,stem):
    fig.savefig(OUT/f'{stem}.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{stem}.svg',bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{stem}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)

plt.rcParams.update({
    'font.family':'DejaVu Sans',
    'font.size':9,
    'axes.titlesize':11,
    'axes.labelsize':9,
    'legend.fontsize':8,
    'xtick.labelsize':8,
    'ytick.labelsize':8,
    'axes.spines.top':False,
    'axes.spines.right':False,
    'svg.fonttype':'none',
    'pdf.fonttype':42,
    'figure.constrained_layout.use':True,
})

def style_time(ax,full=True):
    ax.set_xlim(0,100) if full else ax.set_xlim(80,100)
    ax.set_xticks(np.arange(0,101,20) if full else np.arange(80,101,5))
    ax.set_xlabel('Time (ns)')
    ax.grid(color='#dddddd',lw=.45,alpha=.8)

lig=load_full('ligand_receptor_fit_rmsd')
prot=load_full('protein_CA_rmsd')
contact=load_full('ligand_protein_heavy_contacts_4A')
energy=[read_xvg(BASES[i]/('production_rep1_100ns_all_energy.xvg' if i==0 else f'{PREF[i]}_all_energy.xvg')) for i in range(3)]
boxz=[read_xvg(ROOT/f'boxz_volume_rep{i}.xvg') for i in (1,2,3)]
assert all(a.shape[0]==50001 for a in energy+boxz)

fig,ax=plt.subplots(2,2,figsize=(10.0,6.6))
series=[
    (ax[0,0],lig,10,'51a RMSD after receptor Cα fit (Å)','51a pose vs. each run start'),
    (ax[0,1],prot,10,'Receptor Cα RMSD (Å)','Receptor backbone'),
    (ax[1,0],contact,1,'Heavy-atom pairs within 4 Å','51a–receptor contact pairs'),
]
for axes,arrs,scale,ylabel,title in series:
    for i,arr in enumerate(arrs):
        sample=arr[::10]
        axes.plot(sample[:,0],sample[:,1]*scale,color=COLORS[i],lw=1.15,label=LABELS[i])
    axes.axvspan(80,100,color='#eeeeee',alpha=.65,zorder=-1)
    axes.set_title(title);axes.set_ylabel(ylabel);style_time(axes)
for i,arr in enumerate(energy):
    sample=arr[::50]
    ax[1,1].plot(sample[:,0]/1000,sample[:,3]*sample[:,4],color=COLORS[i],lw=1.15,label=LABELS[i])
ax[1,1].axvspan(80,100,color='#eeeeee',alpha=.65,zorder=-1)
ax[1,1].set_title('Simulation box lateral area')
ax[1,1].set_ylabel('Box X × Box Y (nm²)');style_time(ax[1,1])
ax[0,0].legend(frameon=False,ncol=3,loc='upper left')
fig.suptitle('GPR18–51a: three independent 100 ns production runs',fontsize=13)
save(fig,'Fig1_three_replicates_trajectories')

fig,ax=plt.subplots(1,2,figsize=(10.2,4.1),gridspec_kw={'width_ratios':[1,1.25]})
for i in (1,2,3):
    arr=read_xvg(ROOT/f'last20_ref1_final_vs_rep{i}.xvg')
    assert arr.shape[0]==201 and abs(arr[0,0]-80000)<.001 and abs(arr[-1,0]-100000)<.001
    mean=(arr[:,1]*10).mean()
    ax[0].plot(arr[:,0]/1000,arr[:,1]*10,color=COLORS[i-1],lw=1.25,label=f'Rep. {i} (mean {mean:.2f} Å)')
ax[0].set_title('51a pose vs. replicate 1 final structure')
ax[0].set_ylabel('Receptor-fitted ligand RMSD (Å)')
style_time(ax[0],False)
ax[0].legend(frameon=False,loc='center left',bbox_to_anchor=(0.02,0.55))
with (ROOT/'three_replicates_residue_contact_100ps.csv').open() as handle:
    residues={(row['residue_name']+row['residue_number']):row for row in csv.DictReader(handle)}
selected=('THR83','LYS156','PHE230','ARG173','ILE157','SER245','THR254','MET257')
x=np.arange(len(selected));width=.25
for i in range(3):
    vals=[float(residues[name][f'rep{i+1}_80to100_occupancy'])*100 for name in selected]
    ax[1].bar(x+(i-1)*width,vals,width,color=COLORS[i],label=f'Rep. {i+1}')
ax[1].set_xticks(x,selected,rotation=40,ha='right')
ax[1].set_ylim(0,108)
ax[1].set_ylabel('Frames with contact < 4 Å (%)')
ax[1].set_title('Residue contact occupancy, 80–100 ns')
ax[1].grid(axis='y',color='#dddddd',lw=.45)
ax[1].set_axisbelow(True)
ax[1].legend(frameon=False,ncol=3,loc='upper right')
fig.suptitle('GPR18–51a: pose differences and shared contacts',fontsize=13)
save(fig,'Fig2_pose_and_residue_contacts')

p31={};order={}
with (ROOT/'three_replicates_P31_leaflet_separation_last20_100ps.csv').open() as handle:
    for row in csv.DictReader(handle):
        p31.setdefault(int(row['replicate']),[]).append((float(row['time_ps'])/1000,float(row['P31_layer_mean_separation_nm'])))
with (ROOT/'three_replicates_PA_CH_order_last20_100ps.csv').open() as handle:
    for row in csv.DictReader(handle):
        order.setdefault(int(row['replicate']),[]).append((float(row['time_ps'])/1000,float(row['P2_CH_four_position_mean'])))
assert all(len(p31[i])==len(order[i])==201 for i in (1,2,3))
fig,ax=plt.subplots(2,2,figsize=(10.0,6.6))
for i in range(3):
    e=energy[i][::50];z=boxz[i][::50]
    ax[0,0].plot(e[:,0]/1000,e[:,3]*e[:,4],color=COLORS[i],lw=1.15,label=LABELS[i])
    ax[0,1].plot(z[:,0]/1000,z[:,1],color=COLORS[i],lw=1.15)
    p=np.array(p31[i+1]);o=np.array(order[i+1])
    ax[1,0].plot(p[:,0],p[:,1],color=COLORS[i],lw=1.1)
    ax[1,1].plot(o[:,0],o[:,1],color=COLORS[i],lw=1.1)
for a in ax[0]:style_time(a)
for a in ax[1]:style_time(a,False)
ax[0,0].set_title('Lateral box area');ax[0,0].set_ylabel('Box X × Box Y (nm²)')
ax[0,1].set_title('Box height');ax[0,1].set_ylabel('Box Z (nm)')
ax[1,0].set_title('P31 phosphate layer separation');ax[1,0].set_ylabel('Upper–lower P31 means (nm)')
ax[1,1].set_title('Selected saturated PA-chain C–H orientation');ax[1,1].set_ylabel('P2(CH), four positions')
ax[0,0].legend(frameon=False,ncol=3,loc='upper right')
fig.suptitle('GPR18–51a: global membrane checks',fontsize=13)
save(fig,'Fig3_membrane_checks')
print('Generated 3 figures in PNG, SVG, and PDF:',OUT)
