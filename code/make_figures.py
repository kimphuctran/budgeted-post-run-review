"""Generate publication figures solely from saved data and declared diagrams."""
from pathlib import Path
import json,sys,os,io
os.environ.setdefault('MPLCONFIGDIR','/tmp/qrei-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'pdf.fonttype':42,'savefig.bbox':'tight'})
BLUE='#225b91';TEAL='#1b887a';ORANGE='#c77a28';RED='#b34c4c';GRAY='#666d78';LIGHT='#edf3f8'
LABELS={'fixed_no_review':'Fixed / no review','myopic_no_review':'Myopic / no review',
 'planning_no_review':'Planning / no review','myopic_periodic_review':'Myopic / periodic',
 'planning_periodic_review':'Planning / periodic','planning_random_review':'Planning / random',
 'planning_early_review':'Planning / early','planning_selective_review':'Planning / selective','regime_oracle':'Regime-informed reference'}
SCHEMA={'continuous_univariate':'Continuous UV','binomial_univariate':'Binomial UV','poisson_univariate':'Poisson UV',
        'continuous_multivariate':'Continuous MV','multinomial_multivariate':'Multinomial MV'}
SENSE={'nominal_subset':'Nominal subset','review_cost_0':'Review cost = 0','review_cost_0p02':'Review cost = 0.02',
 'review_error_0':'Response error = 0','review_error_0p4':'Response error = 0.40','review_missing_0p4':'Missing response = 0.40',
 'stay_0p5':'Persistence = 0.50','stay_0p8':'Persistence = 0.80','budget_0':'Budget = 0','budget_8':'Budget = 8',
 'actual_stay_0p5_model_0p95':'Actual persistence 0.50; model 0.95',
 'actual_error_0p4_model_0p1':'Actual error 0.40; model 0.10'}

def save(fig,name):
    for ext in ('pdf','png'):
        buf=io.BytesIO();fig.savefig(buf,format=ext,dpi=160)
        payload=buf.getvalue()
        if len(payload)<100:raise ValueError('Incomplete figure serialization')
        target=OUT/(name+'.'+ext);tmp=target.with_suffix(target.suffix+'.tmp')
        with tmp.open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        os.replace(tmp,target)
    plt.close(fig)

def box(ax,x,y,w,h,label,color=LIGHT,edge=BLUE,size=10):
    # Keep the visible box boundary equal to its declared connector geometry.
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.015',fc=color,ec=edge,lw=1.2))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color='#193041')

def arrow(ax,a,b,color=GRAY,style='-',rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=color,lw=1.3,linestyle=style,connectionstyle=f'arc3,rad={rad}'))

def routed_arrow(ax,points,color=GRAY):
    """Continuous orthogonal route with one arrowhead, at its destination."""
    if len(points)<2:raise ValueError('A connector needs at least two points')
    if len(points)>2:
        xy=np.asarray(points[:-1]);ax.plot(xy[:,0],xy[:,1],color=color,lw=1.3,solid_capstyle='butt',solid_joinstyle='round')
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=12,
                                color=color,lw=1.3,shrinkA=0,shrinkB=2))

def concepts():
    fig,ax=plt.subplots(figsize=(7.2,6.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    box(ax,.27,.87,.46,.10,'Data schema and requested ARL')
    box(ax,.27,.70,.46,.10,'Compatible, independently\ncertified chart configurations')
    box(ax,.27,.53,.46,.10,'Belief + previous chart\n+ review budget + runs remaining')
    box(ax,.27,.36,.46,.10,'Choose one chart; freeze it\nthroughout the monitoring run')
    box(ax,.27,.19,.46,.10,'Observe run length or censoring;\nrequest review when valuable')
    box(ax,.27,.02,.46,.10,'Update belief for the next run')
    for y in [.87,.70,.53,.36,.19]:arrow(ax,(.5,y),(.5,y-.07))
    routed_arrow(ax,[(.73,.07),(.88,.07),(.88,.58),(.73,.58)])
    ax.text(.91,.33,'Next run',rotation=90,ha='center',va='center')
    routed_arrow(ax,[(.27,.24),(.10,.24),(.10,.43)])
    box(ax,.02,.43,.18,.17,'Alarm report:\npattern label\nand validated\nreplay',color='#edf7f3',edge=TEAL,size=9)
    save(fig,'architecture')

    fig,ax=plt.subplots(figsize=(7.2,3.5));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    box(ax,.02,.58,.25,.28,'Fit and calibrate\nreference objects\nand thresholds')
    box(ax,.375,.58,.25,.28,'Independent null\nruns compute\nlower ARL bounds')
    box(ax,.73,.58,.25,.28,'Selection banks\nlearn costs\nand likelihoods')
    box(ax,.375,.05,.25,.27,'Freeze complete\nmodels and\nsettings',color='#edf7f3',edge=TEAL)
    box(ax,.73,.05,.25,.27,'Assessment banks\npaired policy\nreplay',color='#fff4e6',edge=ORANGE)
    arrow(ax,(.27,.72),(.375,.72));arrow(ax,(.625,.72),(.73,.72));arrow(ax,(.855,.58),(.50,.32));arrow(ax,(.625,.185),(.73,.185))
    ax.text(.16,.16,'No assessment outcome\nfeeds back into fitting',ha='center',va='center',fontsize=9,color=GRAY)
    save(fig,'data_separation')

    fig,ax=plt.subplots(figsize=(7.2,3.9));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    for x,y,w,h,s in [(.37,.80,.26,.13,'Hidden regime Z'),(.37,.55,.26,.13,'Current scenario S'),
      (.04,.26,.27,.15,'Observed run\noutcome O'),(.69,.26,.27,.15,'Requested\nresponse Y'),
      (.04,.02,.27,.12,'Chosen chart C'),(.37,.02,.26,.12,'Updated belief')]:box(ax,x,y,w,h,s)
    arrow(ax,(.5,.80),(.5,.68));arrow(ax,(.37,.59),(.175,.41));arrow(ax,(.63,.59),(.825,.41))
    arrow(ax,(.175,.14),(.175,.26));arrow(ax,(.31,.30),(.45,.14));arrow(ax,(.69,.30),(.55,.14))
    ax.text(.5,.37,'O and Y share S\nUse their joint likelihood',ha='center',fontsize=10,color=TEAL)
    save(fig,'joint_information')

    fig,ax=plt.subplots(figsize=(7.2,3.7));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    box(ax,.02,.65,.26,.21,'READY\nChoose chart\nand run ID')
    box(ax,.37,.65,.26,.21,'AWAITING RUN\nRecord selected\nrun result')
    box(ax,.72,.65,.26,.21,'AWAITING REVIEW\nLabel or missing')
    box(ax,.37,.12,.26,.21,'READY / COMPLETE\nUpdate belief\nand budget',color='#edf7f3',edge=TEAL)
    arrow(ax,(.28,.755),(.37,.755));arrow(ax,(.63,.755),(.72,.755))
    routed_arrow(ax,[(.85,.65),(.85,.225),(.63,.225)])
    arrow(ax,(.50,.65),(.50,.33))
    ax.text(.53,.49,'No request',fontsize=9)
    ax.text(.88,.44,'Reply\nrecorded',fontsize=9,ha='left',va='center',linespacing=1.4)
    routed_arrow(ax,[(.37,.225),(.15,.225),(.15,.65)])
    ax.text(.18,.44,'Next run',ha='left',va='center',fontsize=9)
    ax.text(.50,.025,'IDs and state transitions are checked',fontsize=9,ha='center',color=GRAY)
    save(fig,'feedback_states')

    fig,ax=plt.subplots(figsize=(7.2,3.9));ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
    box(ax,.02,.62,.25,.23,'Issued alarm\nRetain original\nhistory')
    box(ax,.375,.62,.25,.23,'Candidate edit\nRespect raw-data\nsupport')
    box(ax,.73,.62,.25,.23,'Replay complete\nfrozen chart from\nretained state')
    box(ax,.375,.09,.25,.23,'Accept only when\nall prefixes are\nbelow the limit',color='#edf7f3',edge=TEAL)
    box(ax,.73,.09,.25,.23,'Explanation report\nKeep issued alarm',color='#edf7f3',edge=TEAL)
    arrow(ax,(.27,.735),(.375,.735));arrow(ax,(.625,.735),(.73,.735))
    routed_arrow(ax,[(.855,.62),(.855,.47),(.50,.47),(.50,.32)])
    arrow(ax,(.625,.205),(.73,.205))
    ax.text(.145,.24,'Terminal-score reduction\nalone is insufficient',ha='center',va='center',fontsize=9,color=RED)
    save(fig,'replay_logic')

def results():
    d=pd.read_csv(ROOT/'results/rl_primary/summary.csv')
    if 'policy' not in d:raise ValueError('summary schema')
    fig,(a,b)=plt.subplots(1,2,figsize=(8.5,4.8),gridspec_kw={'width_ratios':[1.7,1]})
    y=np.arange(len(d));colors=[TEAL if p=='planning_selective_review' else (ORANGE if p=='regime_oracle' else BLUE) for p in d.policy]
    a.barh(y,d.cost,color=colors);a.set_yticks(y,[LABELS[p] for p in d.policy],fontsize=10.5);a.invert_yaxis();a.set_xlabel('Mean total cost per campaign',fontsize=11);a.set_xlim(0,2.10);a.tick_params(axis='x',labelsize=10.5)
    for j,c in enumerate(d.cost):a.text(c+.018,j,f'{c:.4f}',va='center',fontsize=10.5)
    b.barh(y,d.reviews,color=colors);b.set_yticks(y,[]);b.invert_yaxis();b.set_xlabel('Mean review requests',fontsize=11);b.set_xlim(0,5.1);b.tick_params(axis='x',labelsize=10.5)
    for j,c in enumerate(d.reviews):b.text(c+.08,j,f'{c:.2f}',va='center',fontsize=10.5)
    fig.tight_layout();save(fig,'policy_results')

    t=pd.read_csv(ROOT/'results/rl_primary/task_means.csv');p=t.pivot(index=['schema','task_id'],columns='policy',values='cost')
    fig,ax=plt.subplots(figsize=(7.2,4.3));cols=[BLUE,TEAL,ORANGE,GRAY,RED]
    for i,s in enumerate(SCHEMA):
        v=(p.loc[s,'planning_selective_review']-p.loc[s,'planning_no_review']).to_numpy()
        ax.scatter(np.arange(len(v))*.06+i-.21,v,s=34,color=cols[i],zorder=3)
        ax.plot([i-.28,i+.28],[v.mean()]*2,color=cols[i],lw=3)
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(5),[SCHEMA[s].replace(' ','\n',1) for s in SCHEMA]);ax.set_ylabel('Selective minus no-review total cost');ax.set_title('Points: task means; bars: schema means',loc='left',pad=12,fontsize=10)
    fig.tight_layout();save(fig,'task_heterogeneity')

    d=pd.read_csv(ROOT/'results/rl_sensitivity/contrasts.csv');d=d[(d.policy=='planning_selective_review')&(d.comparator=='planning_no_review')]
    fig,ax=plt.subplots(figsize=(8,5.2));yy=np.arange(len(d));est=d.estimate.to_numpy()
    ax.errorbar(est,yy,xerr=np.array([est-d.mc95_low.to_numpy(),d.mc95_high.to_numpy()-est]),fmt='o',color=BLUE,elinewidth=1.5,capsize=3)
    ax.axvline(0,color=GRAY,lw=1);ax.set_yticks(yy,[SENSE[s] for s in d.setting]);ax.invert_yaxis();ax.set_xlabel('Selective minus no-review cost (conditional MC 95% interval)');ax.grid(axis='x',alpha=.15)
    fig.tight_layout();save(fig,'sensitivity')

    df=pd.read_csv(ROOT/'results/cases/prespecified_attribute.csv');d=df[df.policy=='planning_selective_review'];q=d[d['query']]
    fig,ax=plt.subplots(3,1,figsize=(7.2,6.0),sharex=True,gridspec_kw={'height_ratios':[1.4,.8,1]})
    ax[0].plot(d.episode,d.prior,'o-',color=BLUE,label='Prior');ax[0].plot(d.episode,d.posterior,'s-',color=TEAL,label='Posterior after available information',ms=3)
    ax[0].scatter(q.episode,q.posterior,marker='*',s=100,color=ORANGE,zorder=4,label='Review requested');ax[0].set_ylim(-.03,1.06);ax[0].set_ylabel('Belief in regime 1');ax[0].legend(ncol=2,fontsize=10,loc='lower left',bbox_to_anchor=(0,1.07),borderaxespad=0,frameon=False)
    ax[1].step(d.episode,d.chart_id,where='mid',color=BLUE);ax[1].set_yticks([1,2],['MEWMA','LR-CUSUM']);ax[1].set_ylim(.7,2.3)
    ax[2].bar(d.episode,d['T'],color=BLUE,alpha=.8);ax[2].set_ylabel('Run length');ax[2].set_xlabel('Monitoring run');ax[2].set_xticks(np.arange(1,25));ax[2].tick_params(axis='x',labelsize=9.5)
    for a in ax:a.axvline(15.5,color=ORANGE,ls='--',lw=1);a.grid(alpha=.12)
    fig.subplots_adjust(left=.16,right=.98,bottom=.10,top=.85,hspace=.30);save(fig,'attribute_rl_trace')

    sys.path.insert(0,str(ROOT/'code'));from rl import load_model,query_advantage
    model,plans,cfg=load_model(ROOT/'results/rl_primary/models/multinomial_multivariate_000.npz')
    b=np.linspace(0,1,401);gain=query_advantage(model,plans['selective'],cfg,10,2,1,1,b)
    fig,ax=plt.subplots(figsize=(7.2,3.6));ax.plot(b,gain,color=BLUE);ax.axhline(0,color=GRAY,lw=1);ax.fill_between(b,0,gain,where=gain>0,color=TEAL,alpha=.25)
    row=d[d.episode==15].iloc[0];ax.scatter([row.prior],[row.query_advantage],color=ORANGE,s=45,zorder=4)
    ax.set(xlabel='Prior belief in regime 1',ylabel='Net value of requesting review');ax.set_title('10 runs left; 2 tokens; MEWMA; outcome bin 1',loc='left',pad=8,fontsize=9)
    fig.tight_layout();save(fig,'review_value')

def components():
    m=json.loads((ROOT/'results/metropt/summary.json').read_text());d=pd.read_csv(ROOT/'results/metropt/selection.csv')
    fig,ax=plt.subplots(1,2,figsize=(7.6,4.4));x=np.arange(4)
    ax[0].bar(x-.17,d.selection_loss,.34,label='Selection bank',color=BLUE);ax[0].bar(x+.17,d.assessment_loss,.34,label='Assessment bank',color=TEAL)
    ax[0].set_xticks(x,['T2','MEWMA','5-NN','IF']);ax[0].set_ylabel('Mean normalized detection loss');ax[0].legend(fontsize=9.5,loc='lower left',bbox_to_anchor=(0,1.03),borderaxespad=0,frameon=False)
    ax[1].bar(x,m['lower_bounds'],color=BLUE);ax[1].axhline(100,color=RED,ls='--',label='Required ARL = 100');ax[1].set_xticks(x,['T2','MEWMA','5-NN','IF']);ax[1].set_ylabel('Certified lower bound');ax[1].legend(fontsize=9.5,loc='lower left',bbox_to_anchor=(0,1.03),borderaxespad=0,frameon=False)
    fig.subplots_adjust(left=.09,right=.99,bottom=.16,top=.77,wspace=.46);save(fig,'metropt_selection')

    d=pd.read_csv(ROOT/'results/metropt/field_alarm_history.csv');c=m['chosen_index'];h=m['thresholds'][c];tt=np.arange(1,len(d)+1)
    fig,ax=plt.subplots(2,1,figsize=(7.2,5.5),sharex=True)
    ax[0].plot(tt,d['score_'+str(c)],'o-',color=BLUE,label='Original');ax[0].plot(tt,d.edited_selected_score,'s-',color=TEAL,label='Edited replay',ms=3);ax[0].axhline(h,color=RED,ls='--',label='Limit')
    ax[0].set_ylabel('5-NN chart score');ax[0].legend(ncol=3,fontsize=9.5,loc='lower left',bbox_to_anchor=(0,1.04),borderaxespad=0,frameon=False);ax[0].scatter([tt[-1]],[d['score_'+str(c)].iloc[-1]],s=65,facecolors='none',edgecolors=RED,zorder=4)
    feature=m['first_field_alarm']['explanation']['features'][0]
    ax[1].plot(tt,d[feature],color=BLUE,label=feature);ax[1].plot(tt,d['edited_'+feature],color=TEAL,label='Edited '+feature);ax[1].set_ylabel('Pressure (bar)');ax[1].set_xlabel('Retained 10-minute observation bin');ax[1].legend(ncol=2,fontsize=9.5,loc='lower left',bbox_to_anchor=(0,1.04),borderaxespad=0,frameon=False)
    ax[1].set_xlim(.5,len(d)+.8);fig.subplots_adjust(left=.11,right=.98,bottom=.11,top=.90,hspace=.48);save(fig,'metropt_explanation')

    a=json.loads((ROOT/'results/attribute_case/summary.json').read_text())
    # Map the attribute-study output keys to the plotting labels.
    candidates=list((ROOT/'results/attribute_case').glob('*history*.csv'))
    if candidates:
        d=pd.read_csv(candidates[0]);print('attribute history columns',list(d.columns))
    fig,ax=plt.subplots(figsize=(5.6,4.5));cm=np.array(m['confusion_matrix']);im=ax.imshow(cm,cmap='Blues')
    short=['Pressure','Temperature','Variance','Relationship'];ax.set_xticks(range(4),short,rotation=25,ha='right');ax.set_yticks(range(4),short);ax.set(xlabel='Predicted pattern',ylabel='Injected pattern')
    for i in range(4):
        for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.colorbar(im,ax=ax,label='Alarmed assessment runs');fig.tight_layout();save(fig,'metropt_confusion')

if __name__=='__main__':
    concepts();results();components()
    print('Figures generated from saved results.')
