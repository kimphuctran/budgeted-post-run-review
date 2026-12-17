"""Supervised controls for the complete-run operational objective.

Uses exactly the features/learners of revision_supervised.py and the independent
selection banks of revision_operational.py. All eight learners are frozen
before this program opens an assessment bank. The campaign generator matches
the operational baseline, allowing direct paired comparisons.
"""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from rl import Config, automatic_posterior, reviewed_posterior, predict
from revision_supervised import fit_supervised, supervised_chart, supervised_request
from revision_operational import OUT, ROOT, H, METRICS, WEIGHTS, BASE_LOSS

DEST=ROOT/'results/revision_operational_supervised'
ALGORITHMS=['RF','XGB','ANN']

def model_for(tid):
 with np.load(OUT/'models'/f'{tid}.npz') as z:
  model={k[6:]:z[k] for k in z.files if k.startswith('model_')}
  plan={k:z['selective_'+k] for k in ['Q','V']}
 return model,plan

def replay(model,fitted,obs,metrics,gamma,setting,M=1000):
 config=Config();S,C,R=obs.shape;N=config.horizon
 gen=np.random.default_rng(20261118+gamma*17+setting)
 z=np.zeros((M,N),int);z[:,0]=gen.random(M)<.5
 for k in range(1,N):z[:,k]=np.where(gen.random(M)<config.stay,z[:,k-1],1-z[:,k-1])
 ss=(gen.random((M,N,1))>np.cumsum(WEIGHTS,axis=1)[z]).sum(2).clip(0,S-1)
 reps=gen.integers(R,size=(M,N))
 ans=(gen.random((M,N,1))>np.cumsum(model['channel'],axis=1)[ss]).sum(2).clip(0,S)
 rows=[];timings=[]
 for alg in ALGORITHMS:
  for kind in ['stage_none','stage_periodic','distilled_selective']:
   policy=alg+'_'+kind;b=np.full(M,.5);m=np.full(M,config.budget);previous=np.full(M,C)
   cost=np.zeros(M);requests=np.zeros(M);switches=np.zeros(M);sums=np.zeros((M,len(METRICS)))
   choices=np.zeros((M,C),int);elapsed=0.
   for k in range(N):
    n=N-k;tick=time.perf_counter()
    c=supervised_chart(fitted,alg,model,config,b,n,m,previous,distilled=kind=='distilled_selective')
    elapsed+=time.perf_counter()-tick
    o=obs[ss[:,k],c,reps[:,k]];met=metrics[ss[:,k],c,reps[:,k]]
    tick=time.perf_counter()
    if kind=='stage_none':q=np.zeros(M,bool)
    elif kind=='stage_periodic':q=(m>0)&(n>1)&(k%6==0)
    else:q=supervised_request(fitted,alg,model,config,b,n,m,c,o)
    post=automatic_posterior(model,b,c,o)
    if q.any():post[q]=reviewed_posterior(model,b[q],c[q],o[q],ans[q,k])
    b=predict(post,config.stay);elapsed+=time.perf_counter()-tick
    switch=(c!=previous)&(previous!=C)
    cost+=met[:,:4]@BASE_LOSS+config.review_cost*q+config.switch_cost*switch
    sums+=met;requests+=q;switches+=switch;choices[np.arange(M),c]+=1
    m-=q;previous=c
   assert np.all(requests<=config.budget)
   timings.append({'policy':policy,'online_seconds_batched':elapsed,'microseconds_per_run':elapsed/(M*N)*1e6})
   for j in range(M):
    row={'policy':policy,'campaign':j,'cost':cost[j],'requests':requests[j],'switches':switches[j]}
    row.update({name:sums[j,i] for i,name in enumerate(METRICS)})
    row.update({'share_'+str(c):choices[j,c]/N for c in range(C)})
    rows.append(row)
 return rows,timings

def main():
 DEST.mkdir(exist_ok=True);(DEST/'models').mkdir(exist_ok=True)
 tasks=[(g,s,f'g{g}_s{s}') for g in [100,300] for s in range(4)]
 diagnostics=[];timing=[];allrows=[]
 design={'tasks':[t[2] for t in tasks],'campaigns_per_task':1000,'algorithms':ALGORITHMS,
  'training':'Same predetermined learner hyperparameters and information features as revision_supervised.py',
  'objective_weights':BASE_LOSS.tolist(),'label_sources':['one-run simulated expected cost','explicit finite-horizon planner-assisted distillation'],
  'assessment':'Independent nominal operational banks; no nonnormal test paths used for training.',
  'paired_seed':'20261118+17*gamma+setting; exactly matches revision_operational.py'}
 (DEST/'protocol.json').write_text(json.dumps(design,indent=2)+'\n')
 for gamma,setting,tid in tasks:
  model,plan=model_for(tid);path=DEST/'models'/f'{tid}.joblib'
  fitted=fit_supervised(model,Config(),seed=20261118+100000+gamma*17+setting,plan=plan)
  joblib.dump(fitted,path,compress=3)
  for d in fitted['diagnostics']:diagnostics.append({'task':tid,**d})
  print('Operational learners frozen',tid,flush=True)
 (DEST/'classification.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
 for gamma,setting,tid in tasks:
  model,_=model_for(tid);fitted=joblib.load(DEST/'models'/f'{tid}.joblib')
  with np.load(OUT/'banks'/f'{tid}_normal.npz') as z:obs,metrics=z['outcome'],z['metrics']
  rows,times=replay(model,fitted,obs,metrics,gamma,setting)
  for r in rows:r.update(task=tid,gamma=gamma,setting=setting)
  for t in times:t.update(task=tid)
  allrows.extend(rows);timing.extend(times)
  print('Operational learners assessed',tid,flush=True)
 df=pd.DataFrame(allrows);df.to_csv(DEST/'campaigns.csv',index=False)
 pd.DataFrame(timing).to_csv(DEST/'timing.csv',index=False)
 baseline=[]
 for _,_,tid in tasks:
  a=pd.read_csv(OUT/f'campaigns_{tid}.csv')
  baseline.append(a.query("portfolio=='full' and profile=='base' and law=='normal'"))
 base=pd.concat(baseline)
 both=pd.concat([df,base],ignore_index=True)
 summaries=[]
 for policy,g in both.groupby('policy'):
  summaries.append({'policy':policy,'cost':g.cost.mean(),'requests':g.requests.mean(),'switches':g.switches.mean(),
   'event_detection':g.detected_events.sum()/g.event_count.sum(),
   'observation_detection':g.covered_oc.sum()/g.oc_count.sum(),
   'false_per_1000_ic':1000*g.false_count.sum()/g.ic_count.sum(),
   'delay_per_event':H*g.delay.sum()/g.event_count.sum()})
 pd.DataFrame(summaries).to_csv(DEST/'summary.csv',index=False)
 p=both.pivot(index=['task','campaign'],columns='policy',values='cost');contrasts=[]
 # Nine supervised comparisons define one simultaneous family for this
 # extension. They are distinct from the original 40-task comparison family.
 crit=norm.ppf(1-.05/(2*9))
 for alg in ALGORITHMS:
  for kind in ['stage_none','stage_periodic','distilled_selective']:
   other=alg+'_'+kind;d=p['selective']-p[other];means=d.groupby('task').mean()
   se=np.sqrt(sum(v.var(ddof=1)/len(v) for _,v in d.groupby('task')))/len(means)
   contrasts.append({'contrast':'selective - '+other,'difference':d.mean(),'se':se,
     'lower':d.mean()-crit*se,'upper':d.mean()+crit*se,'improved_tasks':int((means<0).sum()),
     'tied_tasks':int((means==0).sum()),'worse_tasks':int((means>0).sum())})
 pd.DataFrame(contrasts).to_csv(DEST/'contrasts.csv',index=False)
 print(pd.DataFrame(summaries).to_string(index=False),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
