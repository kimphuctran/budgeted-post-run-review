"""Publication figure and checked tables for the null-ARL sensitivity."""
from pathlib import Path
from io import BytesIO
import json,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/matched_arl';FIG=ROOT/'figures'
BLUE='#176A9A';ORANGE='#AD4B1A';GRAY='#89939C'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':12,
 'axes.titlesize':12.5,'xtick.labelsize':11.5,'ytick.labelsize':11.5,'legend.fontsize':11.2,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def save(fig,name):
    FIG.mkdir(exist_ok=True)
    for ext in ['pdf','png']:
        stream=BytesIO();fig.savefig(stream,format=ext,dpi=220,bbox_inches=None)
        path=FIG/(name+'.'+ext);tmp=path.with_suffix('.'+ext+'.tmp')
        with open(tmp,'wb') as f:f.write(stream.getvalue());f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    plt.close(fig)

def figure():
    a=pd.read_csv(OUT/'null_alignment.csv');c=pd.read_csv(OUT/'contrasts.csv')
    c=c[c.comparator=='planning_no_review']
    schemas=['continuous_univariate','binomial_univariate','poisson_univariate','continuous_multivariate','multinomial_multivariate']
    fig,axes=plt.subplots(1,2,figsize=(8.6,4.5),gridspec_kw={'width_ratios':[1.12,1.]})
    fig.subplots_adjust(left=.10,right=.98,bottom=.255,top=.77,wspace=.48)
    ax=axes[0]
    for i,schema in enumerate(schemas):
        group=a[a.schema==schema];C=int(group.chart_index.max())+1
        offsets=np.linspace(-.26,.26,C)
        for gamma,shape,extra in [(100,'o',-.035),(300,'s',.035)]:
            for port,color,fill in [('original_limits',GRAY,'none'),('matched_limits',BLUE,BLUE)]:
                rows=group[(group.gamma==gamma)&(group.portfolio==port)].sort_values('chart_index')
                ax.scatter(i+offsets+extra,rows.restricted_mean_over_target,s=28,marker=shape,
                           edgecolor=color,facecolor=fill,linewidth=.9,zorder=4 if port=='matched_limits' else 3)
    ax.set_yscale('log');ax.set_ylim(.78,7.0)
    ax.yaxis.set_major_locator(FixedLocator([1.,1.5,2.,3.,5.]));ax.yaxis.set_major_formatter(FixedFormatter(['1','1.5','2','3','5']));ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(1,color=BLUE,ls='--',lw=1.0,zorder=2)
    ax.set_xlim(-.5,4.5);ax.set_xticks(range(5),['C-UV','Bin.','Pois.','C-MV','Mult.'])
    ax.set_ylabel('Restricted null mean / target',labelpad=8)
    ax.set_title('(a) Independent null assessment',pad=12)
    ax.grid(axis='y',color='#E8EDF1',lw=.8);ax.set_axisbelow(True)
    ax.set_xlabel('Data schema',labelpad=8)
    ax=axes[1]
    for setting,y in [('nominal',0),('persistence_0p5',1)]:
        for port,dy,color,fill in [('original_limits',-.13,GRAY,'none'),('matched_limits',.13,BLUE,BLUE)]:
            row=c[(c.setting==setting)&(c.portfolio==port)].iloc[0]
            ax.plot([row.family95_low,row.family95_high],[y+dy,y+dy],color=color,lw=1.8,zorder=2)
            ax.scatter(row.estimate,y+dy,s=43,facecolor=fill,edgecolor=color,lw=1.2,zorder=3)
    ax.axvline(0,color='#6A7480',ls='--',lw=1);ax.set_ylim(1.55,-.55)
    ax.set_yticks([0,1],['Nominal','Persistence\n0.50'])
    ax.set_xlabel('Cost difference:\nselective minus no review',labelpad=9)
    ax.set_title('(b) Fresh policy assessment',pad=12)
    ax.grid(axis='x',color='#E8EDF1',lw=.8);ax.set_axisbelow(True)
    lo=float(c.family95_low.min());hi=float(c.family95_high.max());span=max(.01,hi-lo)
    ax.set_xlim(lo-.18*span,hi+.18*span)
    handles=[Line2D([0],[0],marker='o',color=GRAY,markerfacecolor='none',linestyle='none',label='Original limits'),
             Line2D([0],[0],marker='o',color=BLUE,markerfacecolor=BLUE,linestyle='none',label='Matched limits'),
             Line2D([0],[0],marker='o',color='#303B44',linestyle='none',label='gamma = 100'),
             Line2D([0],[0],marker='s',color='#303B44',linestyle='none',label='gamma = 300')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.99),ncol=4,frameon=False,columnspacing=1.2,handletextpad=.45)
    save(fig,'matched_arl_sensitivity')
    # Public numerical table used directly in the manuscript fragment.
    e=pd.read_csv(OUT/'exact_attribute_arl.csv')
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{Exact null ARLs of the memoryless attribute charts. The matching target is $1.5\gamma$, while the required minimum remains $\gamma$.}',r'\label{tab:exactmatchedarl}',r'\begin{tabular}{lrrrr}',r'\toprule',r'Schema & $\gamma$ & Original ARL & Matched ARL & Boundary probability \\',r'\midrule']
    for row in e.itertuples():
        label='Binomial' if row.task_id.startswith('binomial') else 'Poisson'
        lines.append(f'{label} & {row.gamma:d} & {row.original_exact_null_arl:.3f} & {row.matched_exact_null_arl:.0f} & {row.boundary_probability:.6f} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'paper/table_matched_exact.tex').write_text('\n'.join(lines)+'\n')
    cc=pd.read_csv(OUT/'contrasts.csv');cc=cc[cc.comparator=='planning_no_review']
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{Selective-minus-no-review cost under the original and approximately matched portfolios. Intervals are conditional Monte Carlo intervals adjusted across all twelve portfolio--law--comparator contrasts.}',r'\label{tab:matchedcontrast}',r'\begin{tabular}{llrr}',r'\toprule',r'Portfolio & Actual law & Difference & Family 95\% interval \\',r'\midrule']
    for row in cc.itertuples():
        portfolio='Original limits' if row.portfolio=='original_limits' else 'Matched limits'
        law='Nominal' if row.setting=='nominal' else 'Persistence 0.50'
        lines.append(f'{portfolio} & {law} & {row.estimate:+.6f} & [{row.family95_low:+.6f}, {row.family95_high:+.6f}] '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'paper/table_matched_contrasts.tex').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':figure()
