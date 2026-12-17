"""Mixed-state monitoring and frozen distribution stress for QRE-26-02891.

New experiment, independent of the original 40-task delay-only assessment.
Run python code/revision_operational.py --stage all. Results and the complete
design are written under results/revision_operational. No limit is tuned on
qualification or assessment outcomes. Truth labels enter evaluation only.
"""
from __future__ import annotations
import argparse, ctypes, dataclasses, hashlib, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gamma as gamma_function
from scipy.stats import norm, t as student_t
from scipy.signal import lfilter
from rl import (Config, solve, choose_chart, query_advantage, automatic_posterior,
                reviewed_posterior, predict, response_channel)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/revision_operational'
NAMES=['Shewhart','EWMA','CUSUM','Sequential-rank EWMA']
SCENARIOS=['in_control','sustained_up','sustained_down','temporary_up','recurrent_up','sustained_scale']
WEIGHTS=np.array([[.25,.35,.05,.20,.10,.05],[.25,.05,.20,.05,.10,.35]])
METRICS=['delay','false_alarm','event_miss','observation_miss','false_count','ic_count',
         'detected_events','event_count','covered_oc','oc_count','alarm_count']
LAWS=['normal','t3','t5','gamma2','gamma5','weibull1p5','weibull3',
      'lognormal0p5','lognormal1','contaminated1pct','contaminated5pct','ar0p3','ar0p6']
BASE_LOSS=np.array([1.,10.,.5,.5])
PROFILES={
 'base':(BASE_LOSS,.01,.005),
 'false_alarm_low':(np.array([1.,2.,.5,.5]),.01,.005),
 'false_alarm_high':(np.array([1.,30.,.5,.5]),.01,.005),
 'miss_low':(np.array([1.,10.,.1,.1]),.01,.005),
 'miss_high':(np.array([1.,10.,1.5,1.5]),.01,.005),
 'review_free':(BASE_LOSS,0.,.005),
 'review_high':(BASE_LOSS,.03,.005),
 'switch_free':(BASE_LOSS,.01,0.),
 'switch_high':(BASE_LOSS,.01,.02)}
H=300
ALERT=10
_RANK=None

def rng(*keys): return np.random.default_rng(np.random.SeedSequence([20261118,2891,*map(int,keys)]))
def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')

def rank_scores(x):
 global _RANK
 if _RANK is None:
  source=ROOT/'code/revision_rank.cpp';binary=ROOT/'revision_work/revision_rank.so'
  binary.parent.mkdir(exist_ok=True)
  if not binary.exists() or binary.stat().st_mtime<source.stat().st_mtime:
   subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(binary)],check=True)
  lib=ctypes.CDLL(str(binary));_RANK=lib.sequential_rank_scores
  _RANK.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.c_int,ctypes.c_int]
 x=np.ascontiguousarray(x,dtype=np.float64);out=np.empty_like(x)
 _RANK(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),*x.shape)
 return out

def iid_rank_scores(generator,R,T):
 tt=np.arange(1,T+1)
 ranks=generator.integers(np.ones(T,dtype=int),tt+1,size=(R,T))
 out=np.zeros((R,T))
 out[:,1:]=(ranks[:,1:]-(tt[1:]+1)/2)*np.sqrt(12/(tt[1:]**2-1))
 return out

def noise(generator,shape,law):
 if law=='normal':return generator.standard_normal(shape)
 if law in ('t3','t5'):
  nu=int(law[1:]);return generator.standard_t(nu,size=shape)*math.sqrt((nu-2)/nu)
 if law.startswith('gamma'):
  k=float(law[5:]);return (generator.gamma(k,size=shape)-k)/math.sqrt(k)
 if law.startswith('weibull'):
  k=float(law[7:].replace('p','.'));mu=gamma_function(1+1/k)
  sd=math.sqrt(gamma_function(1+2/k)-mu*mu)
  return (generator.weibull(k,size=shape)-mu)/sd
 if law.startswith('lognormal'):
  sd=float(law[9:].replace('p','.'));mu=math.exp(sd*sd/2)
  scale=math.sqrt((math.exp(sd*sd)-1)*math.exp(sd*sd))
  return (generator.lognormal(0,sd,size=shape)-mu)/scale
 if law.startswith('contaminated'):
  eps=.01 if '1pct' in law else .05
  z=generator.standard_normal(shape);z*=np.where(generator.random(shape)<eps,5.,1.)
  return z/math.sqrt(1+24*eps)
 if law.startswith('ar'):
  phi=float(law[2:].replace('p','.'));x=generator.standard_normal(shape)
  for j in range(1,shape[1]):x[:,j]=phi*x[:,j-1]+math.sqrt(1-phi*phi)*x[:,j]
  return x
 raise ValueError(law)

def first_scores(x,rank):
 # Chart recursions without resets: equivalent up to the first alarm.
 ew=np.abs(lfilter([.1],[1,-.9],x,axis=1))/math.sqrt(.1/1.9)
 def cus(inc):
  acc=np.cumsum(inc,axis=1);return acc-np.minimum(0,np.minimum.accumulate(acc,axis=1))
 cu=np.maximum(cus(x-.5),cus(-x-.5))
 rw=np.abs(lfilter([.15],[1,-.85],rank,axis=1))/math.sqrt(.15/1.85)
 return np.stack([np.abs(x),ew,cu,rw])

def times(scores,limits):
 alarm=scores>np.asarray(limits)[:,None,None]
 return np.where(alarm.any(axis=2),alarm.argmax(axis=2)+1,scores.shape[-1]+1)

def calibrate():
 rows=[]
 for gamma in (100,300):
  T=4*gamma;R=4096;gen=rng(1,gamma)
  scores=first_scores(noise(gen,(R,T),'normal'),iid_rank_scores(rng(2,gamma),R,T))
  limits=[]
  for score in scores:
   lo,hi=0.,max(20.,float(np.max(score)))
   for _ in range(32):
    mid=(lo+hi)/2;al=score>mid;t=np.where(al.any(1),al.argmax(1)+1,T+1)
    if np.minimum(t,T).mean()<1.6*gamma:lo=mid
    else:hi=mid
   limits.append(hi)
  del scores
  pieces=[]
  for chunk in range(32):
   gen=rng(3,gamma,chunk)
   pieces.append(times(first_scores(noise(gen,(512,T),'normal'),iid_rank_scores(rng(4,gamma,chunk),512,T)),limits))
  tt=np.concatenate(pieces,axis=1);means=np.minimum(tt,T).mean(axis=1)
  radius=(T-1)*math.sqrt(math.log(8/.05)/(2*tt.shape[1]));lower=means-radius
  eligible=lower>=gamma
  if not eligible.any():raise RuntimeError('Empty portfolio; no retuning permitted')
  record={'gamma':gamma,'thresholds':limits,'lcb':lower.tolist(),'restricted_means':means.tolist(),
          'certified':eligible.tolist(),'calibration_n':R,'qualification_n':tt.shape[1],
          'null_horizon':T,'radius':radius,'family_error':.05,'unique_configurations':8}
  dump(OUT/f'qualification_{gamma}.json',record)
  np.savez_compressed(OUT/f'qualification_{gamma}.npz',T=tt)
  for c,name in enumerate(NAMES):rows.append({'gamma':gamma,'chart':name,'limit':limits[c],
   'restricted_arl':means[c],'arl_lower_bound':lower[c],'eligible':eligible[c],
   'censored_fraction':float((tt[c]>T).mean())})
  print('Qualified',gamma,lower.tolist(),flush=True)
 pd.DataFrame(rows).to_csv(OUT/'qualification.csv',index=False)

def episodes(s):
 return {0:[],1:[(75,300)],2:[(75,300)],3:[(75,125)],4:[(60,100),(180,230)],5:[(75,300)]}[s]

def transformed_paths(gen,R,s,setting,law):
 x=noise(gen,(R,H),law)
 shift=[.35,.55,.8,1.1][setting];scale=[1.3,1.5,1.75,2.0][setting]
 for a,b in episodes(s):
  if s==5:x[:,a:b]*=scale
  else:x[:,a:b]+=(-1 if s==2 else 1)*shift
 return x

def execute(x,limits,s):
 R,T=x.shape;rs=rank_scores(x)
 alarms=np.zeros((4,R,T),bool);ew=np.zeros(R);up=np.zeros(R);down=np.zeros(R);rw=np.zeros(R)
 for j in range(T):
  ew=.9*ew+.1*x[:,j];up=np.maximum(0,up+x[:,j]-.5);down=np.maximum(0,down-x[:,j]-.5)
  rw=.85*rw+.15*rs[:,j]
  alarms[0,:,j]=np.abs(x[:,j])>limits[0]
  alarms[1,:,j]=np.abs(ew)/math.sqrt(.1/1.9)>limits[1]
  alarms[2,:,j]=np.maximum(up,down)>limits[2]
  alarms[3,:,j]=np.abs(rw)/math.sqrt(.15/1.85)>limits[3]
  ew[alarms[1,:,j]]=0;up[alarms[2,:,j]]=0;down[alarms[2,:,j]]=0;rw[alarms[3,:,j]]=0
 truth=np.zeros(T,bool)
 for a,b in episodes(s):truth[a:b]=True
 counts=alarms.sum(2);first=np.where(counts>0,alarms.argmax(2)+1,T+1)
 bins=np.searchsorted(np.array([.05,.15,.35,.65,1])*T,first,side='left')
 obs=np.where(counts==0,10,2*bins+(counts>=2)).astype(np.int8)
 cum=np.cumsum(alarms,axis=2,dtype=np.int32)
 prior=np.pad(cum[:,:,:-ALERT],((0,0),(0,0),(ALERT,0)))
 alert=(cum-prior)>0
 false=(alarms & (~truth[None,None,:])).sum(2)
 covered=(alert & truth[None,None,:]).sum(2);oc=int(truth.sum());ic=T-oc
 delay=np.zeros((4,R));detected=np.zeros((4,R))
 for a,b in episodes(s):
  segment=alarms[:,:,a:b];hit=segment.any(2);detected+=hit
  delay+=np.where(hit,segment.argmax(2)+1,b-a)
 E=len(episodes(s));miss=(E-detected)/E if E else np.zeros((4,R))
 uncovered=(oc-covered)/oc if oc else np.zeros((4,R))
 metrics=np.stack([delay/T,false/T,miss,uncovered,false,np.full((4,R),ic),detected,
                   np.full((4,R),E),covered,np.full((4,R),oc),counts],axis=-1)
 assert np.all((metrics[:,:,:4]>=0)&(metrics[:,:,:4]<=1))
 return obs,metrics,alarms

def make_bank(setting,gamma,law,R,phase):
 limits=json.loads((OUT/f'qualification_{gamma}.json').read_text())['thresholds']
 obs=[];metric=[]
 law_index=LAWS.index(law)
 for s in range(len(SCENARIOS)):
  x=transformed_paths(rng(phase,setting,gamma,law_index,s),R,s,setting,law)
  o,m,_=execute(x,limits,s);obs.append(o);metric.append(m)
 return np.stack(obs),np.stack(metric)

def fit_model(obs,metrics,gamma,config,weights=BASE_LOSS,parametric_only=False):
 S,C,R=obs.shape;O=11;p=np.empty((S,C,O))
 for s in range(S):
  for c in range(C):p[s,c]=(np.bincount(obs[s,c],minlength=O)+.5)/(R+.5*O)
 channel=response_channel(S,config.review_error,config.review_missing)
 scenario_cost=np.einsum('scrd,d->sc',metrics[:,:,:,:4],weights)/R
 feasible=np.array(json.loads((OUT/f'qualification_{gamma}.json').read_text())['certified'])
 if parametric_only:feasible[-1]=False
 return {'O':np.einsum('zs,sco->coz',WEIGHTS,p),
 'K':np.einsum('zs,sco,sy->coyz',WEIGHTS,p,channel),
 'cost':np.einsum('zs,sc->cz',WEIGHTS,scenario_cost),
 'scenario_O':p,'scenario_cost':scenario_cost,'weights':WEIGHTS,'channel':channel,
 'feasible':feasible,'H':np.array(H)}

def replay(model,plans,config,obs,metrics,weights,seed,campaigns=1000):
 S,C,R=obs.shape;M=campaigns;N=config.horizon;gen=np.random.default_rng(seed)
 z=np.zeros((M,N),int);z[:,0]=gen.random(M)<.5
 for k in range(1,N):z[:,k]=np.where(gen.random(M)<config.stay,z[:,k-1],1-z[:,k-1])
 ss=(gen.random((M,N,1))>np.cumsum(WEIGHTS,axis=1)[z]).sum(2).clip(0,S-1)
 reps=gen.integers(R,size=(M,N));ans=(gen.random((M,N,1))>np.cumsum(model['channel'],axis=1)[ss]).sum(2).clip(0,S)
 records=[];selections=[]
 for policy in ['fixed','myopic','none','periodic','selective']:
  b=np.full(M,.5);m=np.full(M,config.budget);previous=np.full(M,C)
  total=np.zeros(M);requests=np.zeros(M);switches=np.zeros(M);sums=np.zeros((M,len(METRICS)))
  chart_counts=np.zeros((M,C),int)
  fixed=int(np.where(model['feasible'],model['cost'].mean(1),np.inf).argmin())
  for k in range(N):
   n=N-k
   if policy=='fixed':c=np.full(M,fixed)
   elif policy=='myopic':
    val=(1-b[:,None])*model['cost'][:,0]+b[:,None]*model['cost'][:,1]
    val+=config.switch_cost*((np.arange(C)[None,:]!=previous[:,None])&(previous[:,None]!=C))
    val[:,~model['feasible']]=np.inf;c=val.argmin(1)
   else:c=choose_chart(model,plans[policy],n,m,previous,b)
   o=obs[ss[:,k],c,reps[:,k]];met=metrics[ss[:,k],c,reps[:,k]]
   switch=(c!=previous)&(previous!=C);q=np.zeros(M,bool)
   if policy=='periodic':q=(m>0)&(n>1)&(k%6==0)
   elif policy=='selective':q=(m>0)&(n>1)&(query_advantage(model,plans[policy],config,n,m,c,o,b)>0)
   cost=met[:,:4]@weights+config.switch_cost*switch+config.review_cost*q
   total+=cost;sums+=met;requests+=q;switches+=switch;chart_counts[np.arange(M),c]+=1
   post=automatic_posterior(model,b,c,o)
   if q.any():post[q]=reviewed_posterior(model,b[q],c[q],o[q],ans[q,k])
   b=predict(post,config.stay);m-=q;previous=c
  assert np.all(requests<=config.budget)
  for j in range(M):
   row={'policy':policy,'campaign':j,'cost':total[j],'requests':requests[j],'switches':switches[j]}
   row.update({name:sums[j,i] for i,name in enumerate(METRICS)})
   row.update({'share_'+str(i):chart_counts[j,i]/N for i in range(C)})
   records.append(row)
 return records

def basic_checks():
 x=rng(99).normal(size=(6,25));rs=rank_scores(x)
 for t in range(1,25):
  ranks=1+(x[:,:t]<x[:,t,None]).sum(1)
  expected=(ranks-(t+2)/2)*math.sqrt(12/((t+1)**2-1))
  assert np.allclose(rs[:,t],expected)
  assert np.allclose(rank_scores(x[:,:t+1])[:,-1],expected)
 # A frozen restart calculation is checked against an explicit scalar loop.
 x=np.array([[0.,4.,4.,0.,0.,4.,0.,0.,0.,0.,0.,0.]])
 o,m,a=execute(x,[3,2,2,2],0)
 assert a[0,0].tolist()==[False,True,True,False,False,True,False,False,False,False,False,False]
 assert m[0,0,4]==3 and m[0,0,10]==3
 dump(OUT/'checks.json',{'causal_rank_prefix':True,'rank_formula':True,'restart_false_alarm_count':True})

def design():
 spec={'seed':20261118,'horizon':H,'campaign_runs':24,'budget':4,'alert_observations':ALERT,
 'gammas':[100,300],'settings':[{'shift':a,'scale':b} for a,b in zip([.35,.55,.8,1.1],[1.3,1.5,1.75,2.])],
 'charts':NAMES,'scenarios':SCENARIOS,'scenario_intervals_zero_based':{str(s):episodes(s) for s in range(6)},
 'regime_weights':WEIGHTS.tolist(),'calibration_n':4096,'qualification_n':16384,
 'selection_paths_per_scenario':2048,'nominal_assessment_paths_per_scenario':4096,
 'stress_assessment_paths_per_scenario':2048,'campaigns_per_cell':1000,
 'default_weights':BASE_LOSS.tolist(),'review_cost':.01,'switch_cost':.005,
 'laws':LAWS,'weight_profiles':{k:{'weights':v[0].tolist(),'review':v[1],'switch':v[2]} for k,v in PROFILES.items()},
 'frozen_stress':'All thresholds, fitted nominal outcome kernels and policy values fixed across actual laws.',
 'restart':'Reset each signalled accumulator before next observation; no process repair; retain rank history within run.',
 'rank_scope':'Sequential ranks under continuous IID law; no sensitivity to a stationary whole-run change.',
 'split':'Independent SeedSequence phases for calibration, qualification, selection, nominal assessment, stress, ARL assessment.',
 'uncertainty':'Paired campaign intervals conditional on frozen path banks; task heterogeneity reported separately.',
 'feedback':'Prescribed simulated response channel, error .1, missing .1; no human participants.'}
 path=OUT/'protocol.json'
 # JSON stores tuple interval endpoints as lists; compare canonical values
 # so an unchanged protocol remains executable after its first write.
 canonical=json.loads(json.dumps(spec))
 if path.exists() and json.loads(path.read_text())!=canonical:raise RuntimeError('Frozen design changed')
 dump(path,spec)

def study():
 all_rows=[];start=time.perf_counter()
 for gamma in (100,300):
  for setting in range(4):
   tid=f'g{gamma}_s{setting}';folder=OUT/'banks';folder.mkdir(exist_ok=True)
   sf=folder/f'{tid}_selection.npz';tf=folder/f'{tid}_normal.npz'
   if sf.exists():
    with np.load(sf) as z:so,sm=z['outcome'],z['metrics']
   else:
    so,sm=make_bank(setting,gamma,'normal',2048,10);np.savez_compressed(sf,outcome=so,metrics=sm)
   cfg=Config();model=fit_model(so,sm,gamma,cfg)
   plans={k:solve(model,cfg,k) for k in ['none','periodic','selective']}
   frozen={'model_'+k:v for k,v in model.items()}
   frozen.update({k+'_'+a:v for k,p in plans.items() for a,v in p.items()})
   (OUT/'models').mkdir(exist_ok=True);np.savez_compressed(OUT/'models'/f'{tid}.npz',**frozen)
   if tf.exists():
    with np.load(tf) as z:to,tm=z['outcome'],z['metrics']
   else:
    to,tm=make_bank(setting,gamma,'normal',4096,20);np.savez_compressed(tf,outcome=to,metrics=tm)
   seed=20261118+gamma*17+setting
   for profile,(weights,q,switch) in PROFILES.items():
    config=dataclasses.replace(cfg,review_cost=q,switch_cost=switch)
    mdl=model if profile=='base' else fit_model(so,sm,gamma,config,weights)
    plan=plans if profile=='base' else {k:solve(mdl,config,k) for k in ['none','periodic','selective']}
    rows=replay(mdl,plan,config,to,tm,weights,seed)
    for r in rows:r.update(task=tid,gamma=gamma,setting=setting,law='normal',profile=profile,portfolio='full')
    all_rows.extend(rows)
   mdl=fit_model(so,sm,gamma,cfg,parametric_only=True)
   plan={k:solve(mdl,cfg,k) for k in ['none','periodic','selective']}
   rows=replay(mdl,plan,cfg,to,tm,BASE_LOSS,seed)
   for r in rows:r.update(task=tid,gamma=gamma,setting=setting,law='normal',profile='base',portfolio='parametric')
   all_rows.extend(rows)
   # A complete nominal policy is saved before any nonnormal assessment paths.
   for law in LAWS[1:]:
    bf=folder/f'{tid}_{law}.npz'
    if bf.exists():
     with np.load(bf) as z:ao,am=z['outcome'],z['metrics']
    else:
     ao,am=make_bank(setting,gamma,law,2048,30);np.savez_compressed(bf,outcome=ao,metrics=am)
    rows=replay(model,plans,cfg,ao,am,BASE_LOSS,seed)
    for r in rows:r.update(task=tid,gamma=gamma,setting=setting,law=law,profile='base',portfolio='full')
    all_rows.extend(rows)
   pd.DataFrame([r for r in all_rows if r['task']==tid]).to_csv(OUT/f'campaigns_{tid}.csv',index=False)
   print('Completed',tid,'seconds',round(time.perf_counter()-start,1),flush=True)
 pd.DataFrame(all_rows).to_csv(OUT/'campaigns.csv',index=False)
 summarize()

def summarize():
 frame=pd.read_csv(OUT/'campaigns.csv')
 keys=['portfolio','profile','law','policy']
 rows=[]
 for k,g in frame.groupby(keys):
  x=dict(zip(keys,k));x.update({c:g[c].mean() for c in ['cost','requests','switches']+[f'share_{i}' for i in range(4)]})
  x.update(event_detection=g.detected_events.sum()/g.event_count.sum(),
    observation_detection=g.covered_oc.sum()/g.oc_count.sum(),
    false_per_1000_ic=1000*g.false_count.sum()/g.ic_count.sum(),
    delay_per_event=H*g.delay.sum()/g.event_count.sum(),
    event_missed=1-g.detected_events.sum()/g.event_count.sum())
  rows.append(x)
 pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
 paired=[]
 for (portfolio,profile,law),g in frame.groupby(['portfolio','profile','law']):
  p=g.pivot(index=['task','campaign'],columns='policy',values='cost')
  for other in ['none','periodic','myopic','fixed']:
   delta=p['selective']-p[other];means=delta.groupby('task').mean()
   se=math.sqrt(sum(v.var(ddof=1)/len(v) for _,v in delta.groupby('task')))/len(means)
   # Simultaneous descriptive normal intervals over all 88 reported policy
   # comparisons, including nominal, weights, stress and portfolio ablation.
   q=norm.ppf(1-.05/(2*88))
   paired.append({'portfolio':portfolio,'profile':profile,'law':law,'contrast':'selective - '+other,
    'difference':delta.mean(),'conditional_se':se,'lower':delta.mean()-q*se,'upper':delta.mean()+q*se,'family_size':88,
    'task_min':means.min(),'task_max':means.max(),'improved_tasks':int((means<-1e-10).sum()),
    'tied_tasks':int((means.abs()<=1e-10).sum()),'worse_tasks':int((means>1e-10).sum())})
 pd.DataFrame(paired).to_csv(OUT/'contrasts.csv',index=False)
 print(pd.DataFrame(rows).query("portfolio=='full' and profile=='base' and law=='normal'").to_string(index=False),flush=True)

def arl_study():
 rows=[]
 # Finite horizon restricted means are always labelled as such; raw run
 # lengths retain censor indicators so no infinity is replaced silently.
 R=4096
 for gamma in (100,300):
  T=20*gamma;limits=json.loads((OUT/f'qualification_{gamma}.json').read_text())['thresholds']
  for li,law in enumerate(LAWS):
   for alteration in ['IC','mean0p8','scale1p6']:
    pieces=[]
    for batch in range(R//256):
     gen=rng(60,gamma,li,batch)
     x=noise(gen,(256,T),law)
     if alteration=='mean0p8':x+=.8
     elif alteration=='scale1p6':x*=1.6
     rs=rank_scores(x) if law.startswith('ar') else iid_rank_scores(rng(61,gamma,li,batch),256,T)
     pieces.append(times(first_scores(x,rs),limits))
    tt=np.concatenate(pieces,axis=1)
    for c,name in enumerate(NAMES):
     v=np.minimum(tt[c],T);se=v.std(ddof=1)/math.sqrt(R)
     rows.append({'gamma':gamma,'law':law,'change':alteration,'chart':name,
       'restricted_ARL':v.mean(),'mc_se':se,'lower95':v.mean()-1.96*se,'upper95':v.mean()+1.96*se,
       'censored_fraction':float((tt[c]>T).mean()),'horizon':T,'n':R})
   print('ARL',gamma,law,flush=True)
   pd.DataFrame(rows).to_csv(OUT/'arl.csv',index=False)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','calibrate','study','arl','summarize'],default='all')
 args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);design()
 if args.stage in ('all','calibrate'):
  basic_checks();calibrate()
 if args.stage in ('all','study'):study()
 if args.stage in ('all','arl'):arl_study()
 if args.stage=='summarize':summarize()

if __name__=='__main__':main()
