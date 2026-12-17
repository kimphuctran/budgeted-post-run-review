"""Draw second-revision figures from frozen CSV results as native PGF/LaTeX."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from export_statistical_latex import export_figure, configure_latex

ROOT=Path(__file__).resolve().parents[1]
def result_dir(name):
    local=ROOT/'r2'/name
    return local if local.exists() else ROOT.parent/name

def main():
    configure_latex()
    plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':11,
        'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
    spc=result_dir('spc_metrics')/'results'
    fixed=pd.read_csv(spc/'fixed_shift_metrics.csv')
    null=pd.read_csv(spc/'null_fixed.csv').assign(delta=0.)
    frame=pd.concat([null,fixed],ignore_index=True)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.7),sharey=False)
    styles=[('Shewhart','0.4','--','s'),('EWMA','#145879','-','o'),
            ('CUSUM','#9c5e1b','-.','^'),('Sequential-rank EWMA','0.3',':','d')]
    for ax,g,lab in zip(axes,[100,300],['(a)','(b)']):
        for chart,color,ls,marker in styles:
            sub=frame[(frame.gamma==g)&(frame.chart==chart)].sort_values('delta')
            label='EWMA / all selectors' if chart=='EWMA' else chart
            ax.plot(sub.delta,sub.ARL,color=color,ls=ls,marker=marker,ms=3.5,lw=1.5,label=label)
        ax.set_yscale('log');ax.set_ylim(1,700 if g==300 else 250)
        ax.set_xticks([0,.5,1,1.5,2,3]);ax.set_xlabel('Permanent shift (standard deviations)')
        ax.set_title(f'{lab} Common null target {1.6*g:.0f}',loc='left',pad=10)
        ax.grid(axis='y',alpha=.15,which='both');ax.set_ylabel('Mean run length (observations)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.005),frameon=False)
    fig.subplots_adjust(left=.085,right=.99,top=.88,bottom=.28,wspace=.31)
    export_figure(fig,'r2_spc_runlengths');plt.close(fig)

    nasa=result_dir('case_data')/'nasa_results'
    rows=pd.read_csv(nasa/'tool_results.csv')
    data=rows.pivot(index='tool',columns='policy',values='cost_per_measured_cut').sort_index()
    fig,axes=plt.subplots(1,2,figsize=(7.1,4.2),sharey=True)
    for ax,other,lab in zip(axes,['Planner no review','Best fixed'],['(a)','(b)']):
        diff=data['Planner selective review']-data[other]
        colors=np.where(diff<0,'#145879','#b9783f')
        ax.barh(data.index,diff,height=.65,color=colors,edgecolor='none')
        ax.axvline(0,color='black',lw=.8)
        ax.axvline(diff.mean(),color='black',ls='--',lw=1)
        ax.set_title(f'{lab} Selective minus {other.lower()}',loc='left',pad=11)
        ax.set_xlim(-.66,1.3);ax.set_yticks(range(1,17));ax.invert_yaxis()
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        ax.set_xlabel('Difference in loss per measured cut')
        ax.text(.98,.02,f'Mean = {diff.mean():+.4f}',ha='right',va='bottom',transform=ax.transAxes,
                fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
    axes[0].set_ylabel('Held-out insert set')
    fig.subplots_adjust(left=.08,right=.99,top=.88,bottom=.16,wspace=.16)
    export_figure(fig,'r2_milling_tool_costs');plt.close(fig)

if __name__=='__main__':main()
