"""Figures for the two certificates, using saved experiments only."""
from pathlib import Path
import os,json,io
os.environ.setdefault('MPLCONFIGDIR','/tmp/qrei-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures'
BLUE='#225b91';TEAL='#1b887a';ORANGE='#b87822';GRAY='#596570'
plt.rcParams.update({'font.size':11.5,'axes.labelsize':11.5,'axes.titlesize':12,
 'legend.fontsize':10.5,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

def save(fig,name):
 for ext in ['pdf','png']:
  b=io.BytesIO();fig.savefig(b,format=ext,dpi=200,bbox_inches='tight',pad_inches=.08)
  payload=b.getvalue();assert len(payload)>1000
  p=OUT/f'{name}.{ext}';tmp=p.with_suffix(p.suffix+'.tmp')
  with tmp.open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 plt.close(fig)

def diagram():
 fig,ax=plt.subplots(figsize=(8,5.8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');objects=[]
 def box(x,y,label,fc='#edf3f8',ec=BLUE):
  w,h=.40,.13
  p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.012',fc=fc,ec=ec,lw=1.35)
  ax.add_patch(p);t=ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=11.5,linespacing=1.4)
  objects.append((p,t))
 def edge(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',color=GRAY,lw=1.35,mutation_scale=13,shrinkA=1,shrinkB=3))
 box(.04,.82,'Declared null law\nFitted and calibrated charts')
 box(.56,.82,'Selection paths and costs\nLearn outcome models')
 box(.04,.60,'Independent ARL certificate\nEligible chart portfolio')
 box(.56,.60,'Freeze candidate policies\nand no-review baseline')
 box(.04,.38,'Declared campaign laws\nFresh paired validation')
 box(.56,.38,'Maximum upper cost bound\nRequire non-deterioration',fc='#edf7f3',ec=TEAL)
 box(.04,.11,'Deploy a passing candidate\nChoose among eligible charts',fc='#edf7f3',ec=TEAL)
 box(.56,.11,'Retain the baseline\nChoose among eligible charts',fc='#fff4e6',ec=ORANGE)
 edge((.24,.82),(.24,.73));edge((.76,.82),(.76,.73))
 edge((.44,.665),(.56,.665));edge((.76,.60),(.76,.51));edge((.44,.445),(.56,.445))
 # Distinct output ports, routed away from all node text.
 ax.plot([.65,.65,.24],[.38,.305,.305],color=GRAY,lw=1.35)
 edge((.24,.305),(.24,.24));edge((.84,.38),(.84,.24))
 ax.text(.40,.337,'At least one passes',ha='center',fontsize=10.5,color=TEAL)
 ax.text(.86,.305,'None\npasses',ha='left',va='center',fontsize=10.5,color=ORANGE)
 ax.text(.50,.02,'One complete chart stays fixed within each monitoring run',ha='center',fontsize=11)
 fig.canvas.draw();renderer=fig.canvas.get_renderer();margins=[]
 for p,t in objects:
  pb=p.get_window_extent(renderer);tb=t.get_window_extent(renderer)
  margin=min(tb.x0-pb.x0,pb.x1-tb.x1,tb.y0-pb.y0,pb.y1-tb.y1)*72/fig.dpi
  assert margin>2.5,(t.get_text(),margin)
  margins.append({'label':t.get_text(),'minimum_margin_pt':margin})
 save(fig,'deployment_certificates')
 (ROOT/'audit/deployment_diagram_geometry.json').write_text(json.dumps({'status':'passed','node_margins':margins},indent=2)+'\n')

def certificate():
 d=pd.read_csv(ROOT/'results/certificate_study/retention_summary.csv')
 fig,axes=plt.subplots(1,3,figsize=(8.4,3.6),sharey=True)
 for ax,J in zip(axes,[8,32,128]):
  z=d[(d['mode']=='mixed')&(d.gamma==100)&(d.portfolio_size==J)]
  mat=z.pivot(index='certification_size',columns='arl_ratio',values='mean_retention_fraction').reindex(index=[512,2048,8192],columns=[.8,1.,1.2,1.5,2.]).values*100
  im=ax.imshow(mat,vmin=0,vmax=100,cmap='cividis',aspect='auto')
  ax.set_xticks(range(5),['0.8','1.0','1.2','1.5','2.0']);ax.set_yticks(range(3),['512','2,048','8,192']);ax.set_title(f'{J} candidate charts',pad=10)
  ax.set_xlabel('True ARL / target')
  for r in range(3):
   for c in range(5):ax.text(c,r,f'{mat[r,c]:.0f}',ha='center',va='center',fontsize=11,color='white' if mat[r,c]<45 else '#111111')
 axes[0].set_ylabel('Null paths per chart')
 fig.subplots_adjust(left=.11,right=.99,top=.80,bottom=.30,wspace=.20)
 cax=fig.add_axes([.27,.08,.50,.045]);fig.colorbar(im,cax=cax,orientation='horizontal',label='Eligible configurations (%)')
 save(fig,'certificate_retention')

def gate():
 d=pd.read_csv(ROOT/'results/gate/summary.csv');d=d[d.environment=='nominal']
 styles=[('empirical_bernstein_entrywise','EB entrywise',ORANGE,'--','s',5),
         ('empirical_bernstein_iut','EB maximum',BLUE,'-','o',4),
         ('hoeffding_iut','Hoeffding maximum',GRAY,':','^',4)]
 fig,axes=plt.subplots(1,3,figsize=(8.1,3.6),sharey=True)
 for ax,scope,title in zip(axes,['nominal','mild','broad'],['Nominal law','Four mild laws','Eight broad laws']):
  for meth,label,color,ls,m,ms in styles:
   x=d[(d['set']==scope)&(d.method==meth)].sort_values('n')
   ax.plot(x.n,x.accepted_tasks,color=color,ls=ls,marker=m,ms=ms,lw=1.6,label=label)
  ax.set_xscale('log');ax.set_xticks([2000,10000,50000,200000],['2k','10k','50k','200k'])
  ax.set_ylim(-.35,10.35);ax.set_yticks([0,2,4,6,8,10]);ax.set_title(title,pad=10);ax.set_xlabel('Validation campaigns / law')
  ax.grid(axis='y',alpha=.15)
 axes[0].set_ylabel('Tasks with accepted policy / 10')
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,1.0),ncol=3,frameon=False,fontsize=10.3)
 fig.subplots_adjust(left=.09,right=.99,bottom=.18,top=.74,wspace=.20)
 save(fig,'gate_acceptance')

def gate_scope():
 d=pd.read_csv(ROOT/'results/gate/summary.csv');d=d[(d.n==200000)&(d.method=='empirical_bernstein_iut')]
 u=pd.read_csv(ROOT/'results/gate/ungated_summary.csv');u=u[u.candidate=='selective_nominal']
 names=['nominal','persistence_0p9','error_0p2','missing_0p3','persistence_0p8','persistence_0p5','error_0p4','scenario_missing']
 labels=['Nominal','Persistence 0.90','Label error 0.20','Missingness 0.30','Persistence 0.80','Persistence 0.50','Label error 0.40','Scenario-dependent missingness']
 fig,axes=plt.subplots(1,2,figsize=(8.2,5.2),sharey=True)
 for ax,scope,title in zip(axes,['nominal','broad'],['Validation: nominal law','Validation: all eight laws']):
  for offset,kind,col,marker in [(-.10,'ungated',ORANGE,'s'),(.10,'gated',BLUE,'o')]:
   z=(u if kind=='ungated' else d[d['set']==scope]).set_index('environment').reindex(names)
   means=z.difference.to_numpy();err=1.96*z.mc_se.to_numpy()
   ax.errorbar(means,np.arange(8)+offset,xerr=err,fmt=marker,color=col,ms=4,lw=1.2,capsize=2,label='Nominal selective' if kind=='ungated' else 'Deployed policy')
  ax.axvline(0,color=GRAY,lw=.8);ax.set_title(title,pad=13)
  ax.set_xlabel('Campaign cost difference\nfrom no-review baseline');ax.grid(axis='x',alpha=.15)
  ax.set_yticks(range(8),labels);ax.set_xlim(-.033,.039)
 axes[0].invert_yaxis()
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.63,1),ncol=2,frameon=False)
 fig.subplots_adjust(left=.29,right=.99,bottom=.24,top=.82,wspace=.20)
 save(fig,'gate_scope')

if __name__=='__main__':
 OUT.mkdir(exist_ok=True);diagram();certificate();gate();gate_scope()
