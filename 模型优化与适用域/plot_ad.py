from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
models=[('RBF','RBF'),('RBF_Poly','RBF + polynomial'),('RBF_Poly_Sigmoid','RBF + polynomial + sigmoid')]
fig,axes=plt.subplots(1,3,figsize=(15,4.7),sharex=True)
for ax,(stem,title) in zip(axes,models):
    with (root/f'AD_recomputed_{stem}.csv').open() as f:
        rows=list(csv.DictReader(f))
    for split,color in [('train','#0072B2'),('test','#D55E00')]:
        x=[float(r['h']) for r in rows if r['split']==split]
        y=[float(r['residual_div_train_RMSE']) for r in rows if r['split']==split]
        ax.scatter(x,y,label=split,color=color,s=30,alpha=.85,edgecolor='white',linewidth=.3)
    ax.axvline(18/41,color='#222222',linestyle='--',lw=1,label='h* = 0.439')
    ax.axhline(3,color='#777777',linestyle=':',lw=1)
    ax.axhline(-3,color='#777777',linestyle=':',lw=1)
    ax.set(title=title,xlabel='Leverage including intercept',xlim=(0,1.04))
    ax.grid(alpha=.2)
    if stem=='RBF_Poly_Sigmoid':
        ax.set_yscale('symlog',linthresh=3)
        ax.set_ylim(-1000,1000)
        ax.set_ylabel('Residual / train RMSE (symlog)')
    else:
        ax.set_ylim(-8,8)
        ax.set_ylabel('Residual / train RMSE')
axes[0].legend(frameon=False,fontsize=8,loc='lower right')
fig.suptitle('Recomputed applicability-domain diagnostics; 41 training and 10 tuning compounds')
fig.text(.5,.01,'The same ten compounds were used during hyperparameter search; they are not an independent external test.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.94))
for ext in ('png','pdf','svg'):
    fig.savefig(root/f'适用域_三模型复核.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
