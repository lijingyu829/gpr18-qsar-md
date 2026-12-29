from pathlib import Path
import json
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51_control/04_analysis')
a=Path('/mnt/d/24321/QSAR/分子对接/GPR18_51a_MD/04_gromacs/selected_apl115/post_analysis')
colors={'51':'#222222','51a_rep1':'#0072B2','51a_rep2':'#D55E00','51a_rep3':'#009E73'}
summary={'window_ns':[80,100],'sampling_ps':100,'definition':{'Rg':'GROMACS gmx gyrate, Protein selection, mass weighting','SASA':'GROMACS gmx sasa, Protein surface/output, default 0.14 nm probe, 24 dots per sphere; protein-only geometric surface, excludes ligand/lipid occlusion'}}
curves={}
for name,folder,tag in [('51',out,'51'),('51a_rep1',a,'rep1'),('51a_rep2',a,'rep2'),('51a_rep3',a,'rep3')]:
    summary[name]={};curves[name]={}
    for metric,stem in [('Rg_nm','protein_rg'),('protein_only_SASA_nm2','protein_sasa')]:
        path=folder/f'{stem}_{tag}_last20_100ps.xvg'
        x=np.loadtxt(path)
        assert x.shape[0]==201 and abs(x[0,0]-80000)<.1 and abs(x[-1,0]-100000)<.1,(path,x.shape,x[[0,-1],0])
        y=x[:,1];t=x[:,0]/1000
        summary[name][metric]={'mean':float(y.mean()),'frame_sd':float(y.std(ddof=1)),'80to90_mean':float(y[t<90].mean()),'90to100_mean':float(y[t>=90].mean())}
        curves[name][metric]=(t,y)
def make_figure(names,stem,title):
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name in names:
        for axis,metric in [(ax[0],'Rg_nm'),(ax[1],'protein_only_SASA_nm2')]:
            t,y=curves[name][metric]
            axis.plot(t,y,color=colors[name],lw=1.1,label=f'{name}: {y.mean():.2f}')
    for axis,panel,ylabel in [(ax[0],'Protein radius of gyration','Mass-weighted Rg (nm)'),(ax[1],'Protein-only geometric surface','SASA (nm²)')]:
        axis.set(title=panel,xlabel='Time (ns)',ylabel=ylabel,xlim=(80,100));axis.grid(alpha=.25);axis.legend(fontsize=8,frameon=False)
    fig.suptitle(title);fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(out/f'{stem}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
make_figure(('51a_rep1','51a_rep2','51a_rep3'),'51a_three_replicates_Rg_SASA_80to100','51a: three independent simulations')
make_figure(('51','51a_rep2'),'51_vs_51a_Rg_SASA_80to100','51 vs 51a replicate 2')
(out/'51_vs_51a_Rg_SASA_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(summary,indent=2,ensure_ascii=False))
