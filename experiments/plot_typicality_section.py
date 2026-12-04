"""Paper figures from saved samples, with Theorem 1 and Markov from Eq. (18)."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/paper/canonical_typicality'
OUT=ROOT/'figures/paper/canonical_typicality'
OUT.mkdir(parents=True,exist_ok=True)
rows=[{key:float(value) for key,value in row.items()} for row in csv.DictReader((DATA/'size_summary.csv').open())]
n14_count=int(next(r['samples'] for r in rows if r['N']==14))
colors={0.:'#277da8',.5:'#c76c28'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharex=True,sharey=True,layout='constrained')
for ax,h in zip(axes,[0.,.5]):
    r=next(r for r in rows if r['N']==14 and r['h']==h)
    a=np.load(DATA/f'size_N14_h{h:g}.npz');D=a['distances']
    assert np.isclose(D.mean(),r['mean_D'])
    assert np.isclose(r['PSW'],np.sqrt(4/r['d_B_eff']))
    assert np.all((D>=0)&(D<=.1)), 'Expand histogram range to include every sample'
    ax.hist(D,bins=np.linspace(0,.1,121),density=True,color=colors[h],alpha=.72)
    ax.axvline(D.mean(),c='black',lw=1.5,label=f'Sample mean = {D.mean():.4f}')
    ax.axvline(r['PSW'],c='#27834a',ls='--',lw=1.7,
               label=f'Mean bound = {r["PSW"]:.4f}')
    ax.set(title=f'h = {h:g}'+(' (integrable)' if h==0 else ''),
           xlabel=r'$D=\|\rho_S-\Omega_S\|_1$',xlim=(0,.1),ylim=(0,95))
    ax.text(.97,.73,f'$d_R={int(r["d_R"])}$\n'+r'$d_E^{\mathrm{eff}}$'+f' = {r["d_B_eff"]:.1f}',
            transform=ax.transAxes,ha='right',va='top',fontsize=10,
            bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=4))
    ax.legend(loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=1,fontsize=10)
axes[0].set_ylabel('Probability density over Haar states')
fig.supxlabel(r'$\mathbb{E}[D]\leq\sqrt{d_S/d_E^{\mathrm{eff}}}$',fontsize=10)
save(fig,'01_individual_state_distributions')

fig,ax=plt.subplots(figsize=(6.5,4.7),layout='constrained')
for h in [0.,.5]:
    rs=sorted([r for r in rows if r['h']==h],key=lambda r:r['N'])
    N=[r['N'] for r in rs]
    ax.errorbar(N,[r['mean_D'] for r in rs],yerr=[r['se_D'] for r in rs],
                     fmt='o-',color=colors[h],capsize=3,label=f'h={h:g}: sample mean ± SE')
    ax.plot(N,[r['PSW'] for r in rs],'s--',color=colors[h],alpha=.8,label=f'h={h:g}: mean bound')
ax.set(xlabel='Total spins N (system remains two spins)',xticks=[6,8,10,12,14],yscale='log',
       ylabel='Mean trace norm / upper bound',ylim=(.025,.9))
ax.grid(axis='y',which='both',alpha=.13)
ax.legend(frameon=False,fontsize=9)
fig.supxlabel(r'$\mathbb{E}[D]\leq\sqrt{d_S/d_E^{\mathrm{eff}}}$',fontsize=10)
save(fig,'03_environment_size_and_mean_bound')
print(OUT)


# A tail bound lives on probability-versus-threshold axes, not on density axes.
fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
for col,h in enumerate([0.,.5]):
    r=next(r for r in rows if r['N']==14 and r['h']==h)
    a=np.load(DATA/f'size_N14_h{h:g}.npz');D=a['distances']
    dr=r['d_R'];b=r['PSW'];C=1/(18*np.pi**3)
    x=np.linspace(0,2,4001)
    bound=np.ones_like(x);mask=x>b
    bound[mask]=np.minimum(1,2*np.exp(-C*dr*(x[mask]-b)**2))
    markov=np.ones_like(x)
    markov[mask]=b/x[mask]
    ordered=np.sort(D)
    xx=np.r_[0,ordered,2];emp=np.r_[1,1-np.arange(1,len(D)+1)/len(D),0]
    first=b+np.sqrt(np.log(2)/(C*dr));eta95=b+np.sqrt(np.log(40)/(C*dr))
    default=b+dr**(-1/3)
    for row in [0,1]:
        ax=axes[row,col]
        ax.step(xx,emp,where='post',color=colors[h],lw=1.5,label=f'Empirical tail ({len(D):,} draws)')
        ax.plot(x,bound,c='#c43c39',lw=1.6,label='Theorem 1 upper bound')
        ax.plot(x,markov,c='#27834a',ls='--',lw=1.7,label='Markov from Eq. (18) upper bound')
        ax.set(xlabel=r'Distance threshold $x$',ylabel=r'Tail probability $\Pr(D\geq x)$',
               ylim=(-.025,1.08),xlim=(0,2 if row==0 else .1))
        ax.grid(alpha=.12)
    axes[0,col].plot(default,1,'o',mfc='white',mec='gray',label=r'$\epsilon=d_R^{-1/3}$ (capped at 1)')
    axes[0,col].set_title(f'h={h:g}: full range of D')
    axes[0,col].text(.98,.57,f'95% distance guarantees:\nTheorem 1: {eta95:.3f}; Markov: {b/.05:.3f}',ha='right',va='top',
                     transform=axes[0,col].transAxes,fontsize=9,
                     bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    axes[0,col].legend(loc='upper right',fontsize=8,frameon=False)
    axes[1,col].set_title(f'h={h:g}: zoom into the observed distances')
fig.suptitle('N=14: upper-tail bounds from Theorem 1 and Markov\n'
             r'$b=\sqrt{d_S/d_E^{\mathrm{eff}}},\quad \epsilon=x-b>0;\quad$ use the trivial bound 1 when $x\leq b$',fontsize=13)
fig.supxlabel(f'Zero empirical tail means no exceedances in these {n14_count:,} draws, not proof of zero population probability.',fontsize=10)
save(fig,'02_theorem1_tail_bound_scan')


fig,axes=plt.subplots(1,2,figsize=(11,5),squeeze=False,layout='constrained')
comparison=[]
crossovers=[]
for col,h in enumerate([0.,.5]):
    r=next(r for r in rows if r['N']==14 and r['h']==h)
    D=np.load(DATA/f'size_N14_h{h:g}.npz')['distances']
    dr=r['d_R'];b=r['PSW'];C=1/(18*np.pi**3)
    x=np.linspace(0,2,4001)
    lower=np.zeros_like(x);mask=x>b
    lower[mask]=np.maximum(0,1-2*np.exp(-C*dr*(x[mask]-b)**2))
    markov_lower=np.zeros_like(x)
    markov_lower[mask]=1-b/x[mask]
    crossover=brentq(lambda z: np.log(2*z/b)-C*dr*(z-b)**2,b,2)
    crossovers.append(dict(h=h,crossover_D=crossover,mean_bound=b,
                           markov_95_threshold=b/.05,theorem1_95_threshold=b+np.sqrt(np.log(40)/(C*dr))))
    empirical=np.searchsorted(np.sort(D),x,side='right')/len(D)
    for i,z in enumerate(x):
        comparison.append(dict(h=h,threshold_D=z,empirical_CDF=empirical[i],
                               theorem1_CDF_lower=lower[i],markov_CDF_lower=markov_lower[i],
                               combined_CDF_lower=max(lower[i],markov_lower[i])))
    xx=np.r_[0,np.sort(D),2];yy=np.r_[0,np.arange(1,len(D)+1)/len(D),1]
    first=b+np.sqrt(np.log(2)/(C*dr));eta95=b+np.sqrt(np.log(40)/(C*dr))
    for row in [0]:
        ax=axes[row,col]
        ax.step(xx,yy,where='post',color=colors[h],lw=1.7,label='Observed cumulative fraction')
        ax.plot(x,lower,c='#c43c39',lw=1.7,label='Theorem 1 guaranteed fraction')
        ax.plot(x,markov_lower,c='#27834a',ls='--',lw=1.8,label='Markov from mean bound guaranteed fraction')
        ax.set(xlabel=r'Distance threshold $x$',ylabel=r'Fraction within $x$: $F(x)=\Pr(D\leq x)$',
               ylim=(-.025,1.08),xlim=(0,2))
        ax.grid(alpha=.12)
    axes[0,col].set_title(f'h={h:g}')
    axes[0,col].text(.98,.54,f'Theorem 1 becomes stronger for x>{crossover:.3f}',ha='right',va='top',
                     transform=axes[0,col].transAxes,fontsize=9,
                     bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    axes[0,col].legend(loc='lower right',fontsize=8,frameon=False)
fig.suptitle('N=14: cumulative distribution versus two rigorous bounds\n'
             r'Theorem 1: $F(x)\geq\max\{0,1-2e^{-Cd_R(x-b)^2}\}$ for $x>b$'
             '\n'+r'Markov + mean bound: $F(x)\geq\max\{0,1-b/x\}$ for $x>0$; $b=\sqrt{d_S/d_E^{\mathrm{eff}}}$',fontsize=12)
save(fig,'02_theorem1_cumulative_bound_scan')
for filename,records in [('N14_probability_bound_comparison.csv',comparison),('N14_bound_crossovers.csv',crossovers)]:
    with (DATA/filename).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
