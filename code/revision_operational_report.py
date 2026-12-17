"""Build tables and figures exclusively from executed revision experiments."""
from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from revision_operational import ROOT, OUT, NAMES, LAWS, rng, transformed_paths, execute, episodes

FIG=ROOT/'figures'
LABEL={'normal':'Normal','t3':r'Student $t_3$','t5':r'Student $t_5$',
 'gamma2':r'Gamma shape 2','gamma5':'Gamma shape 5','weibull1p5':'Weibull shape 1.5',
 'weibull3':'Weibull shape 3','lognormal0p5':'Lognormal log-SD 0.5','lognormal1':'Lognormal log-SD 1',
 'contaminated1pct':'Contamination 1%','contaminated5pct':'Contamination 5%',
 'ar0p3':r'AR(1), $\phi=0.3$','ar0p6':r'AR(1), $\phi=0.6$'}
POL={'fixed':'Fixed chart','myopic':'Exact one-run','none':'No-review planner','periodic':'Periodic planner','selective':'Selective planner'}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'savefig.bbox':'tight'})

def escaped(s):
 # Escape prose without converting mathematical subscripts into literal underscores.
 return ''.join(part if i%2 else part.replace('%',r'\%').replace('_',r'\_')
                for i,part in enumerate(re.split(r'(\$[^$]*\$)',str(s))))
def fmt(x,k=3):return f'{x:.{k}f}'
def table(rows,header,caption,label,cols='Xrrrrrr',small='small',long=False):
 if not long:
  return '\n'.join([r'\begin{table}[htbp]',r'\centering'+'\\'+small,
   r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabularx}{\linewidth}{@{}'+cols+'@{}}',
   r'\toprule',header+r'\\',r'\midrule',*[' & '.join(row)+r'\\' for row in rows],
   r'\bottomrule',r'\end{tabularx}',r'\end{table}'])
 return '\n'.join([r'\begingroup\small',r'\begin{longtable}{@{}'+cols+'@{}}',
   r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\toprule',header+r'\\\midrule\endfirsthead',
   r'\toprule',header+r'\\\midrule\endhead',*[' & '.join(row)+r'\\' for row in rows],
   r'\bottomrule',r'\end{longtable}',r'\endgroup'])

def figures(s,c,a):
 # Diagnostic of actual repeated alarms on a prespecified recurrent path.
 lim=json.loads((OUT/'qualification_100.json').read_text())['thresholds']
 x=transformed_paths(rng(70,1,100,4),1,4,1,'normal');o,m,alarm=execute(x,lim,4)
 fig,ax=plt.subplots(2,1,figsize=(8.1,4.7),sharex=True,gridspec_kw={'height_ratios':[1.3,1]})
 t=np.arange(1,301)
 ax[0].plot(t,x[0],lw=.75,color='#234b70');ax[0].set_ylabel('Observation')
 ax[0].set_title('(a) Prespecified recurrent-change record',loc='left',fontsize=11)
 for l,r in episodes(4):
  for z in ax:z.axvspan(l+1,r,color='#efbb79',alpha=.3,lw=0)
 for ci in range(4):
  locations=np.flatnonzero(alarm[ci,0])+1
  ax[1].vlines(locations,ci-.28,ci+.28,color='#a92f26',lw=1.2)
  for loc in locations:ax[1].plot([loc,min(300,loc+9)],[ci,ci],color='#426c95',lw=4,alpha=.55)
 ax[1].set_yticks(range(4),NAMES);ax[1].invert_yaxis();ax[1].set_xlabel('Observation within the run')
 ax[1].set_title('(b) Signals and ten-observation alerts',loc='left',fontsize=11)
 ax[1].set_xlim(1,300);fig.tight_layout(h_pad=1.2)
 fig.savefig(FIG/'revision_restart.pdf');fig.savefig(FIG/'revision_restart.png',dpi=160);plt.close(fig)
 dump={'path_rule':'First path from seed phase70,setting1,gamma100,scenario4; not selected by cost.',
  'metrics':{NAMES[c]:{name:float(m[c,0,k]) for k,name in enumerate(__import__('revision_operational').METRICS)} for c in range(4)}}
 (OUT/'worked_restart.json').write_text(json.dumps(dump,indent=2)+'\n')
 # Point estimates of restricted null ARL relative to gamma.
 fig,axs=plt.subplots(1,2,figsize=(9.4,6.4),sharey=True)
 for ax,g in zip(axs,[100,300]):
  mat=a.query('gamma==@g and change=="IC"').pivot(index='law',columns='chart',values='restricted_ARL').reindex(LAWS)[NAMES]/g
  im=ax.imshow(mat,aspect='auto',cmap='RdYlBu',norm=TwoSlopeNorm(vmin=0,vcenter=1,vmax=3.4))
  for i in range(len(LAWS)):
   for j in range(4):ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8.5)
  ax.set_xticks(range(4),['Shewhart','EWMA','CUSUM','Rank\nEWMA'])
  ax.set_title(r'ARL target $\gamma='+str(g)+'$',fontsize=11)
  ax.set_yticks(range(len(LAWS)),[LABEL[l] for l in LAWS])
 fig.subplots_adjust(left=.26,right=.89,wspace=.15,bottom=.09,top=.93)
 cax=fig.add_axes([.92,.16,.018,.68]);fig.colorbar(im,cax=cax,label='Restricted null mean / target')
 fig.savefig(FIG/'revision_frozen_arl.pdf');fig.savefig(FIG/'revision_frozen_arl.png',dpi=160);plt.close(fig)
 # Joint cost and review use across declared economic preferences.
 profiles=['base','false_alarm_low','false_alarm_high','miss_low','miss_high','review_free','review_high','switch_free','switch_high']
 labels=['Default','False-alarm weight 2','False-alarm weight 30','Miss weights 0.1','Miss weights 1.5','Review charge 0','Review charge 0.03','Switch charge 0','Switch charge 0.02']
 sub=c.query("portfolio=='full' and law=='normal' and contrast=='selective - none'").set_index('profile').loc[profiles]
 use=s.query("portfolio=='full' and law=='normal' and policy=='selective'").set_index('profile').loc[profiles]
 fig,ax=plt.subplots(1,2,figsize=(8.7,4.8),sharey=True,gridspec_kw={'width_ratios':[1.5,1]})
 y=np.arange(len(profiles));x=sub.difference.to_numpy()
 ax[0].errorbar(x,y,xerr=np.stack([x-sub.lower,sub.upper-x]),fmt='o',color='#234b70',capsize=3,markersize=4)
 ax[0].axvline(0,color='0.4',lw=.8);ax[0].set_yticks(y,labels);ax[0].invert_yaxis()
 ax[0].set_xlabel('Selective minus no-review cost');ax[0].set_title('(a) Paired cost difference',loc='left',fontsize=11)
 ax[1].barh(y,use.requests,color='#b46a35',height=.55);ax[1].set_xlim(0,4.35)
 for i,v in enumerate(use.requests):ax[1].text(v+.04,i,f'{v:.2f}',va='center',fontsize=8.5)
 ax[1].set_xlabel('Mean requested reviews');ax[1].set_title('(b) Review use',loc='left',fontsize=11)
 fig.tight_layout();fig.savefig(FIG/'revision_cost_weights.pdf');fig.savefig(FIG/'revision_cost_weights.png',dpi=160);plt.close(fig)

def main_text(s,c,a,u,uc):
 base=s.query("portfolio=='full' and law=='normal' and profile=='base'").set_index('policy')
 contrast=c.query("portfolio=='full' and law=='normal' and profile=='base' and contrast=='selective - none'").iloc[0]
 rows=[]
 order=['fixed','none','periodic','selective','RF_stage_none','XGB_stage_none','ANN_stage_none',
 'RF_distilled_selective','XGB_distilled_selective','ANN_distilled_selective']
 for policy in order:
  q=u.set_index('policy').loc[policy]
  name=POL.get(policy,policy.replace('_stage_none',', one-run').replace('_distilled_selective',', distilled'))
  rows.append([name,fmt(q.cost,4),fmt(q.requests),fmt(q.false_per_1000_ic),fmt(100*q.event_detection,2),fmt(100*q.observation_detection,2),fmt(q.delay_per_event,2)])
 tab=table(rows,r'Policy & Cost & Requests & FA/1000 & Event (\%) & Coverage (\%) & Delay',
 'Complete-run monitoring over eight tasks and 1,000 paired campaigns per task. FA/1000 counts false signals per 1,000 in-control observations. Event detection, observation coverage and delay pool their relevant denominators. Delay includes the full episode length for missed episodes. Distilled classifiers use planner-derived labels.',
 'tab:operational-main',small='footnotesize')
 stress=[]
 for law in ['normal','t3','gamma2','weibull1p5','lognormal1','contaminated5pct','ar0p3','ar0p6']:
  q=s.query("portfolio=='full' and profile=='base' and policy=='selective' and law==@law").iloc[0]
  stress.append([escaped(LABEL[law]),fmt(q.cost,4),fmt(q.false_per_1000_ic),fmt(100*q.event_detection,2),fmt(100*q.observation_detection,2),fmt(q.requests)])
 tabstress=table(stress,r'Actual law & Cost & FA/1000 & Event (\%) & Coverage (\%) & Requests',
 'Selected frozen-policy stress results. All nonnormal laws have zero mean and unit variance before a change. The observation generator changes; limits, nominal outcome model, policy tables and response model remain fixed. Complete results for all thirteen laws are reported in the supplement.',
 'tab:distribution-stress',cols='Xrrrrr',small='footnotesize')
 text=r'''\subsection{Mixed in-control and out-of-control periods}
\label{sec:operational-experiment}
The complete-run experiment crosses four change settings with
$\gamma\in\{100,300\}$, giving eight continuous univariate tasks.
Each 300-observation run is wholly in control or contains a sustained
positive shift, sustained negative shift, temporary shift, two separate
positive-shift episodes, or a sustained scale increase. The four location
magnitudes are 0.35, 0.55, 0.8 and 1.1 standard deviations; their scale
multipliers are 1.3, 1.5, 1.75 and 2.0. Changes begin after an in-control
prefix. Exact intervals and regime mixtures are fixed in
Appendix~\ref{app:operationalexperiments}. Figure~\ref{fig:restart-example}
shows the alarm and alert conventions on a prespecified recurrent path.

\begin{figure}[htbp]
\centering\includegraphics[width=\linewidth]{../figures/revision_restart.pdf}
\caption{Complete-run execution on a prespecified path. Shading marks the
two true change episodes for evaluation. Red ticks are issued signals;
blue segments are ten-observation alerts. Each signal resets its chart
accumulator before the next observation, without repairing the process.
The sequential-rank chart retains its within-run rank history.}
\label{fig:restart-example}
\end{figure}

Shewhart, EWMA, CUSUM and the sequential-rank EWMA form the portfolio.
For each target, 4,096 independent null paths calibrate limits to a
restricted mean of $1.6\gamma$ through $4\gamma$; a further 16,384
paths qualify them. The error 0.05 is shared across the eight distinct
chart--target configurations. All pass, with lower ARL bounds between
$1.542\gamma$ and $1.570\gamma$. Calibration is not repeated in
response to qualification or alternative results.
The selection and nominal assessment banks contain 2,048 and 4,096
paths per scenario. An eleven-category summary combines the first-alarm
bin and alarm count. Campaigns retain 24 runs, four available requests,
regime persistence 0.95 and the original simulated response quality.
The default weights are $(w_D,w_F,w_M,w_U)=(1,10,0.5,0.5)$,
with a ten-observation alert and charges $c_q=0.01$, $c_s=0.005$.

TABLE_MAIN

Selective planning has mean cost SELECT_COST, compared with
NONE_COST for no-review planning. The paired difference is
DIFF, with simultaneous conditional interval INTERVAL over the
88 reported operational-policy contrasts. This comparison does not
establish an improvement under the default weights. Event detection is
about 95\%, whereas only about 46\% of out-of-control observations
fall inside an alert. First-signal delay alone would obscure that
difference. The planner makes REQUESTS requests per campaign and
has lower cost than the periodic policy, whose four requests mostly add
charges without a corresponding performance gain.

The RF, XGBoost and ANN competitors are trained again using the
operational costs and eleven-category outcome model, with the same
features, predetermined hyperparameters and independent data separation
as in Section~\ref{sec:supervised-comparison}. Their one-run/no-review
and distilled-policy costs are close to the selective planner. All six
corresponding intervals, adjusted within the nine supervised operational
contrasts, include zero. Periodic supervised policies cost approximately
7.374, and their higher cost is predominantly attributable to review
charges. The extension therefore provides no general advantage of
finite-horizon planning over simpler no-review selection for these
default operational preferences.

Each weight-sensitivity policy is recomputed from the same selection
paths under its declared weights; assessment paths remain independent.
Increasing both miss weights to 1.5 raises selective review use to
0.859 requests, while a request charge of 0.03 removes review entirely.
Free review leads to 3.673 requests on average. Figure~\ref{fig:cost-weights}
reports costs relative to the no-review policy optimized for the same
weights. Absolute costs under different weight vectors are not directly
comparable. At the higher miss weights, the selective-minus-no-review
difference is $-0.014899$ with simultaneous interval
$[-0.026127,-0.003672]$; free review gives $-0.008982$ with interval
$[-0.017562,-0.000402]$. These two comparisons locate a conditional benefit
within the specified sensitivity grid, without changing the default result.
The rank chart is never selected under the nominal default
model, so adding it leaves these nominal policy results unchanged.
Portfolio membership alone does not force a model-based selector to
use a distributionally more stable chart.

\begin{figure}[htbp]
\centering\includegraphics[width=\linewidth]{../figures/revision_cost_weights.pdf}
\caption{Operational preferences and review use. Each row re-optimizes
the policies for the stated preference. Error bars are conditional normal
intervals with Bonferroni adjustment across 88 operational comparisons.
They describe Monte Carlo uncertainty for the fixed simulated banks.}
\label{fig:cost-weights}
\end{figure}

\RevisionAlertMainText

\subsection{Frozen distribution and autocorrelation stress}
\label{sec:frozen-stress}
The nominal limits, selection kernel and policy are retained while the
actual observations follow standardized Student distributions with
three or five degrees of freedom, Gamma shapes two or five, Weibull
shapes 1.5 or three, lognormal log-standard deviations 0.5 or one,
or normal mixtures with 1\% or 5\% contamination at standard deviation
five. Stationary Gaussian AR(1) laws have correlations 0.3 or 0.6.
Each nonnormal assessment bank contains 2,048 fresh paths per scenario.
The change timing, magnitude, response mechanism and paired campaign
design remain fixed. This isolates departure from the nominal process
law without giving the selector access to the true alternative family.

TABLE_STRESS

For the selective policy, false signals rise from 3.721 per 1,000
in-control observations under the normal law to 28.553 under AR(1)
correlation 0.6. Its event detection increases in that case because
signals become more frequent, while total cost rises from 7.3373 to
9.0421. Under the more skewed lognormal law, event detection falls
to 92.23\%, coverage falls to 37.80\% and cost rises to 9.2864.
The selected portfolio shares remain approximately balanced between
EWMA and CUSUM; the frozen nominal model does not learn a new
distribution from these assessment records.

Separate first-stopping-time simulations use 4,096 paths per chart,
law and target, with censoring at $20\gamma$. Figure~\ref{fig:frozen-arl}
shows restricted null means rather than treating censored paths as
completed runs. At target 100, the Shewhart mean falls from 181.97
under normal observations to 46.29 under the more skewed lognormal
law. At target 300, CUSUM falls from 551.04 to 149.19 under 5\%
contamination. The sequential-rank null means stay near their nominal
values for every IID continuous law, as predicted by
Proposition~\ref{prop:rankinvariance}; they fall to 26.53 and 41.28
under AR(1) correlation 0.6 at targets 100 and 300. The qualification
guarantee thus remains conditional on its stated null law, and
distribution-free ranks do not protect against serial dependence.
Restricted post-change means, Monte Carlo standard errors and
censoring fractions are given for every chart and law in
Appendix~\ref{app:operationalexperiments}.

\begin{figure}[htbp]
\centering\includegraphics[width=\linewidth]{../figures/revision_frozen_arl.pdf}
\caption{Frozen-limit null performance. Each cell is the restricted
mean first-alarm time through $20\gamma$, divided by the nominal target.
Values below one show reduced restricted null performance relative to
the nominal target; they do not alone establish an uncensored ARL violation.
Parameters and limits are unchanged. The largest censoring fraction
is 0.00391, so the figure does not assert exact uncensored ARLs.}
\label{fig:frozen-arl}
\end{figure}
'''
 return text.replace('TABLE_MAIN',tab).replace('TABLE_STRESS',tabstress).replace('SELECT_COST',fmt(base.loc['selective','cost'],6)).replace('NONE_COST',fmt(base.loc['none','cost'],6)).replace('DIFF',f'${contrast.difference:+.6f}$').replace('INTERVAL',f'$[{contrast.lower:.6f},{contrast.upper:.6f}]$').replace('REQUESTS',fmt(base.loc['selective','requests']))

def appendix_text(s,c,a,u,uc):
 text=r'''\section{Complete-run simulation specification and results}
\label{app:operationalexperiments}
The eight tasks share the normal in-control law with mean zero and
variance one. Their four paired location/scale settings are
$(0.35,1.3)$, $(0.55,1.5)$, $(0.8,1.75)$ and $(1.1,2.0)$.
The target ARLs are 100 and 300, and each run has 300 observations.
The six scenarios are wholly in control; a positive location change
over observations 76--300; a negative change over 76--300; a temporary
positive change over 76--125; recurrent positive changes over
61--100 and 181--230; and a scale change over 76--300.
Regime probabilities for these scenarios are respectively
$(0.25,0.35,0.05,0.20,0.10,0.05)$ and
$(0.25,0.05,0.20,0.05,0.10,0.35)$.
The persistent regime starts with probability one half and stays with
probability 0.95. Requested labels identify one of the six scenarios,
with missingness 0.1 and, conditional on a response, error 0.1 spread
uniformly over the other five labels. These are prescribed simulated
responses.

The Shewhart score is $|X_t|$. EWMA uses smoothing 0.1 and its
asymptotic null standard deviation; the two-sided CUSUM uses reference
value 0.5. The rank EWMA uses \eqref{eq:mainrankscore}, smoothing 0.15
and scale $\sqrt{0.15/1.85}$. Every comparison uses a strict threshold
exceedance. The first-alarm bins have upper endpoints
$0.05H,0.15H,0.35H,0.65H,H$. A signalled run combines its bin with
the count category one or at least two; an unsignalled run has its own
category. This gives eleven outcomes. Selection counts receive a
pseudocount of one half per category. True state and episode boundaries
are used only to evaluate losses.

The random generator uses independent SeedSequence phases for
calibration, qualification, selection, nominal assessment, distribution
stress and first-ARL assessment. Null calibration has 4,096 paths per
target and aims at restricted mean $1.6\gamma$ through $4\gamma$.
Qualification has 16,384 fresh paths and Hoeffding error $0.05/8$ per
distinct chart--target pair. Independent insertion ranks generate the
rank chart's IID null law. Changed-path ranks are calculated from their
observed prefixes. A Fenwick-tree implementation was checked against
direct prefix ranks and invariance under monotone transformations.
All complete-run policies are fitted before their assessment paths
are read. The scenario costs, filters and action values stay frozen
in distributional stress. Cost-weight sensitivity instead recomputes
all compared plans for each new preference vector.

The 176 task--setting cells consist of eight tasks and 22 settings:
nine nominal preference profiles, the nominal portfolio without the
rank chart, and twelve nonnormal or dependent laws with the full
portfolio. Each cell has 1,000 paired campaigns for five policies.
Conditional normal intervals use the within-task paired variance and
Bonferroni adjustment across 88 aggregate policy comparisons.
The eight tasks are a specified design, not a random industrial sample.
Independent process-bank estimation and preference elicitation remain
additional uncertainty sources. The separate supervised operational
comparison freezes all eight task-specific learner sets before opening
assessment banks and adjusts its nine learner contrasts together.

\subsection{Calibration and nominal supervised comparison}
Table~\ref{tab:operationalqualification} records the frozen limits and
their independent normal-null lower bounds. Table~\ref{tab:operational-supervised-contrasts}
reports each nominal supervised comparison on the same operational objective.
'''
 q=pd.read_csv(OUT/'qualification.csv');rows=[]
 for _,r in q.iterrows():rows.append([str(int(r.gamma)),r.chart,fmt(r['limit'],5),fmt(r.restricted_arl,2),fmt(r.arl_lower_bound,2),fmt(100*r.censored_fraction,2)])
 text+=table(rows,r'Target & Chart & Limit & Restricted mean & Lower bound & Censored (\%)',
 'Independent normal-null qualification through four times the target. The lower bound concerns the uncensored first ARL under the qualification law.',
 'tab:operationalqualification',cols='rXrrrr')
 rows=[]
 for _,r in uc.iterrows():
  name=r.contrast.replace('selective - ','').replace('_stage_none',', one-run, no review').replace('_stage_periodic',', one-run, periodic').replace('_distilled_selective',', planner distillation')
  rows.append([escaped(name),fmt(r.difference,6),f'[{r.lower:.6f}, {r.upper:.6f}]'])
 text+=table(rows,r'Supervised policy & Difference & Simultaneous conditional interval',
 'Selective-planner cost minus supervised-policy cost for the eight complete-run tasks. Intervals adjust jointly for nine comparisons. Stage labels minimize one-run cost; distilled labels come from the finite-horizon planner.',
 'tab:operational-supervised-contrasts',cols='Xrr',small='footnotesize')
 text+=r'''\subsection{Cost-weight sensitivity}
Table~\ref{tab:operational-weight-results} compares policies optimized
for the same preference vector. Its intervals quantify conditional paired
uncertainty, rather than uncertainty about the chosen cost weights.
'''
 rows=[]
 sens=s.query("portfolio=='full' and law=='normal' and policy=='selective'")
 for _,r in sens.iterrows():
  d=c.query("portfolio=='full' and law=='normal' and contrast=='selective - none' and profile==@r.profile").iloc[0]
  profile_names={'base':'Default','false_alarm_high':'False-alarm weight 30','false_alarm_low':'False-alarm weight 2',
   'miss_high':'Both miss weights 1.5','miss_low':'Both miss weights 0.1','review_free':'Review charge 0',
   'review_high':'Review charge 0.03','switch_free':'Switch charge 0','switch_high':'Switch charge 0.02'}
  rows.append([profile_names[r.profile],fmt(r.cost,5),fmt(r.requests),fmt(d.difference,6),f'[{d.lower:.5f}, {d.upper:.5f}]'])
 text+=table(rows,r'Preference profile & Cost & Requests & Difference & Simultaneous interval',
 r'Selective policies recomputed for each preference. The contrast is against no-review planning recomputed for the same objective. The default delay weight is one, false-alarm weight ten and both miss weights 0.5; other values are specified in Figure~\ref{fig:cost-weights}.',
 'tab:operational-weight-results',cols='Xrrrr',small='footnotesize')
 text+=r'''\RevisionAlertAppendix

\subsection{Frozen-law campaign results}
Table~\ref{tab:operational-all-laws} gives all thirteen assessment laws
under the same frozen nominal selector. The recorded detection and
false-alarm rates retain their distinct denominators.
'''
 rows=[]
 for law in LAWS:
  r=s.query("portfolio=='full' and law==@law and profile=='base' and policy=='selective'").iloc[0]
  rows.append([escaped(LABEL[law]),fmt(r.cost,4),fmt(r.false_per_1000_ic),fmt(100*r.event_detection,2),fmt(100*r.observation_detection,2),fmt(r.delay_per_event,2),fmt(r.requests)])
 text+=table(rows,r'Law & Cost & FA/1000 & Event (\%) & Coverage (\%) & Delay & Requests',
 'Complete selective-policy results under frozen distribution and dependence stress. Means pool 8,000 campaigns per law. All policy-level and task-level results are supplied in machine-readable form.',
 'tab:operational-all-laws',small='footnotesize')
 text+=r'\subsection{Restricted first-stopping-time means}'+'\n'
 text+=r'''The following tables retain each chart's original threshold. ``IC''
denotes an unchanged null path, ``mean'' adds 0.8 to every observation,
and ``scale'' multiplies every observation by 1.6 from the start.
These first-stopping-time alternatives differ from the complete-run
changes after an in-control prefix. A whole-run location or positive
scale transformation leaves the sequential ranks unchanged, so that
chart cannot detect these particular alternatives. Entries report
$\mathbb E[\min(T,20\gamma)]$ estimates, Monte Carlo standard errors
and the percentage of paths censored. None is silently interpreted as
an exact uncensored ARL. Independent IID rank paths are generated from
their known insertion-rank law; AR paths use ranks of their actual
correlated observations. The same random draws are paired across the
three start-of-run changes within a law.
'''
 for gamma in [100,300]:
  for change,clabel in [('IC','in-control'),('mean0p8','location change of 0.8'),('scale1p6','scale multiplier 1.6')]:
   rows=[]
   for law in LAWS:
    q=a.query('gamma==@gamma and change==@change and law==@law').set_index('chart')
    rows.append([escaped(LABEL[law])]+[f'{q.loc[n,"restricted_ARL"]:.2f} ({q.loc[n,"mc_se"]:.2f}; {100*q.loc[n,"censored_fraction"]:.2f})' for n in NAMES])
   text+=table(rows,r'Law & Shewhart & EWMA & CUSUM & Rank EWMA',
    f'Restricted first-stopping-time means for {clabel}, target {gamma}. Each cell gives mean (Monte Carlo SE; censored percentage), from 4,096 paths through {20*gamma} observations.',
    f'tab:arl-{gamma}-{change}',cols='Xrrrr',small='scriptsize')
   text+='\n\\FloatBarrier\n'
 return text

def main():
 s=pd.read_csv(OUT/'summary.csv');c=pd.read_csv(OUT/'contrasts.csv');a=pd.read_csv(OUT/'arl.csv')
 sup=ROOT/'results/revision_operational_supervised';u=pd.read_csv(sup/'summary.csv');uc=pd.read_csv(sup/'contrasts.csv')
 figures(s,c,a)
 (ROOT/'paper/revision_operational_results.tex').write_text(main_text(s,c,a,u,uc))
 (ROOT/'paper/revision_operational_appendix.tex').write_text(appendix_text(s,c,a,u,uc))
 print('Operational text, tables and figures generated from saved results.')
if __name__=='__main__':main()
