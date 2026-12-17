"""Three exact numerical figures for factorial, stress and bank-refresh studies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'
BLUE='#176A9A';ORANGE='#AD4B1A';GRAY='#6A7480'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.5,'axes.labelsize':11.5,
    'axes.titlesize':12.5,'xtick.labelsize':11.5,'ytick.labelsize':11.5,
    'legend.fontsize':11.5,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f'{name}.pdf',bbox_inches=None)
    fig.savefig(FIG/f'{name}.png',dpi=200,bbox_inches=None)
    plt.close(fig)

def factorial():
    c=pd.read_csv(ROOT/'results/expanded/contrasts.csv')
    c=c[(c.group=='matched')&(c.comparator=='planning_no_review')]
    fig,axes=plt.subplots(1,3,figsize=(8,3.3),sharey=True)
    fig.subplots_adjust(left=.095,right=.88,bottom=.22,top=.79,wspace=.20)
    norm=TwoSlopeNorm(vmin=-.05,vcenter=0,vmax=.05)
    for ax,charge in zip(axes,[0,.01,.03]):
        a=c[np.isclose(c.charge,charge)].pivot(index='persistence',columns='error',values='estimate').reindex(index=[.5,.8,.95],columns=[.1,.4,.75]).to_numpy()
        im=ax.imshow(a,cmap='RdBu_r',norm=norm,aspect='equal',interpolation='nearest')
        ax.set_xticks(range(3),['0.10','0.40','0.75']);ax.set_yticks(range(3),['0.50','0.80','0.95'])
        ax.set_xlabel('Response error',labelpad=7)
        ax.set_title(f'Review charge {charge:.2f}',pad=10)
        for i in range(3):
            for j in range(3):
                v=a[i,j]
                ax.text(j,i,'0.000' if abs(v)<.0005 else f'{v:+.3f}',ha='center',va='center',fontsize=11.5,color='white' if abs(v)>.034 else '#142839')
        ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',bottom=False,left=False)
        for sp in ax.spines.values():sp.set_visible(False)
    axes[0].set_ylabel('Regime persistence',labelpad=8)
    cbax=fig.add_axes([.905,.285,.015,.445]);cb=fig.colorbar(im,cax=cbax)
    cb.set_ticks([-.05,0,.05]);cb.ax.set_yticklabels(['-0.05','0','0.05']);cb.ax.tick_params(labelsize=10.5)
    fig.text(.5,.95,'Total-cost difference: selective review minus no review',ha='center',va='top',fontsize=12.5)
    save(fig,'factorial_review')

def stress():
    c=pd.read_csv(ROOT/'results/expanded/contrasts.csv')
    c=c[(c.group=='stress')&(c.comparator=='planning_no_review')]
    labels={'nominal':'Nominal law','persistence_0p5':'Persistence 0.50','persistence_0p8':'Persistence 0.80','persistence_0p99':'Persistence 0.99',
            'response_error_0p4':'Response error 0.40','response_error_0p75':'Response error 0.75','missing_0p5':'Missing replies 0.50','all_missing':'All replies missing',
            'biased_errors':'Biased incorrect labels','scenario_missing':'Scenario-dependent missingness',
            'persistence_break':'Persistence drops after run 12','response_degradation':'Response quality drops after run 12'}
    fig,ax=plt.subplots(figsize=(8,5.6));fig.subplots_adjust(left=.43,right=.97,bottom=.15,top=.84)
    yy=np.arange(len(c))
    for i,row in enumerate(c.itertuples()):
        color=BLUE if row.estimate<0 else ORANGE
        ax.plot([row.family95_low,row.family95_high],[i,i],color=color,lw=1.4,alpha=.65,zorder=2)
        ax.plot([row.mc95_low,row.mc95_high],[i,i],color=color,lw=4.0,zorder=3)
        ax.scatter(row.estimate,i,s=35,color=color,edgecolors='white',linewidths=.6,zorder=4)
    ax.set_yticks(yy,[labels[s] for s in c.setting]);ax.invert_yaxis()
    ax.axvline(0,color=GRAY,lw=1.1,ls='--',zorder=1)
    ax.set_xlim(-.032,.033);ax.set_xticks([-.03,-.015,0,.015,.03],['-0.030','-0.015','0','0.015','0.030'])
    ax.set_xlabel('Total-cost difference: selective minus no review',labelpad=9)
    ax.grid(axis='x',color='#E9EDF0',lw=.8);ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=GRAY,lw=4,label='Pointwise 95% interval'),Line2D([0],[0],color=GRAY,lw=1.4,alpha=.65,label='117-contrast family interval')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.99),ncol=1,frameon=False,handlelength=2.6,labelspacing=.55)
    save(fig,'stress_review')

def refreshed():
    a=pd.read_csv(ROOT/'results/refresh/schema_contrasts.csv');a=a[a.comparator=='planning_no_review']
    total=pd.read_csv(ROOT/'results/refresh/contrasts.csv');total=total[total.comparator=='planning_no_review']
    names=['continuous_univariate_000','binomial_univariate_000','poisson_univariate_000','continuous_multivariate_000','multinomial_multivariate_000']
    labels=['Continuous, univariate','Binomial, univariate','Poisson, univariate','Continuous, multivariate','Multinomial, multivariate','Five-task aggregate']
    fig,ax=plt.subplots(figsize=(8,4.9));fig.subplots_adjust(left=.31,right=.975,bottom=.17,top=.82)
    for setting,offset,color,marker,label in [('nominal',-.13,BLUE,'o','Nominal law'),('persistence_0p5',.13,ORANGE,'s','Actual persistence 0.50')]:
        rows=[a[(a.setting==setting)&(a.task_id==tid)].iloc[0] for tid in names]+[total[total.setting==setting].iloc[0]]
        x=np.array([r.estimate for r in rows]);lo=np.array([r.outer95_low for r in rows]);hi=np.array([r.outer95_high for r in rows])
        ax.errorbar(x,np.arange(6)+offset,xerr=np.stack([x-lo,hi-x]),fmt=marker,color=color,markersize=5.7,elinewidth=1.7,capsize=3.0,label=label)
    ax.axvline(0,color=GRAY,ls='--',lw=1.0);ax.axhline(4.5,color='#B6C1C9',lw=.8)
    ax.set_yticks(range(6),labels);ax.invert_yaxis();ax.set_xlim(-.10,.13)
    ax.set_xticks([-.10,-.05,0,.05,.10],['-0.10','-0.05','0','0.05','0.10'])
    ax.set_xlabel('Total-cost difference: selective minus no review',labelpad=9)
    ax.grid(axis='x',color='#E9EDF0',lw=.8);ax.set_axisbelow(True)
    ax.legend(loc='lower center',bbox_to_anchor=(.40,1.06),ncol=2,frameon=False,columnspacing=1.5,handlelength=1.5)
    fig.text(.5,.97,'Eight independent bank and model refreshes per task',ha='center',va='top',fontsize=12.5)
    save(fig,'refreshed_banks')

if __name__=='__main__':factorial();stress();refreshed()
