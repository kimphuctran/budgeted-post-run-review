"""Independent conditional campaign certification of frozen feedback policies.

The guarantees condition on the supplied finite assessment bank. Candidate
selection, sample sizes, environment sets and error allocations are frozen
before qualification.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from rl import Config, fit_model, solve, save_model, load_model
from expanded_replay import draw_tape, replay_policy

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gate'
SCHEMAS=['continuous_univariate','binomial_univariate','poisson_univariate','continuous_multivariate','multinomial_multivariate']
TASKS=[f'{s}_{j:03d}' for s in SCHEMAS for j in range(2)]
SIZES=[2000,10000,50000,200000]
TEST_N=20000
DELTA=.05
CANDIDATES=[('selective_nominal',{}),('selective_persistence_0p8',{'stay':.8}),('selective_cautious_review',{'review_cost':.03})]
ENVIRONMENTS=[
 ('nominal',{'stay':.95,'review_error':.1,'review_missing':.1}),
 ('persistence_0p9',{'stay':.9,'review_error':.1,'review_missing':.1}),
 ('error_0p2',{'stay':.95,'review_error':.2,'review_missing':.1}),
 ('missing_0p3',{'stay':.95,'review_error':.1,'review_missing':.3}),
 ('persistence_0p8',{'stay':.8,'review_error':.1,'review_missing':.1}),
 ('persistence_0p5',{'stay':.5,'review_error':.1,'review_missing':.1}),
 ('error_0p4',{'stay':.95,'review_error':.4,'review_missing':.1}),
 ('scenario_missing',{'stay':.95,'review_error':.1,'review_missing':.1,'scenario_missing':[.05,.15,.35,.60]}),
]
SETS={'nominal':[0],'mild':[0,1,2,3],'broad':list(range(8))}
METHODS=['empirical_bernstein_iut','empirical_bernstein_entrywise','hoeffding_iut']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,obj):Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def seed(tid,phase,e):
 return int(hashlib.sha256(f'QREI-gate-20261030:{tid}:{phase}:{e}'.encode()).hexdigest()[:15],16)

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 design={'tasks':TASKS,'candidate_policies':CANDIDATES,'baseline':'nominal planning without review',
         'base_config':dataclasses.asdict(Config()),'actual_review_cost':.01,'actual_switch_cost':.005,
         'complete_campaign_laws':ENVIRONMENTS,'environment_sets':SETS,'validation_sizes':SIZES,
         'assessment_campaigns_per_law_task':TEST_N,'delta':DELTA,'methods':METHODS,
         'error_allocation':'delta/(tasks*candidates*sets*sample_sizes*methods); no environment factor for IUT',
         'range':'2*(N*d_max+(N-1)*switch_cost)+B*review_cost; d_max from frozen paired finite bank before campaigns',
         'selection':'argmin maximum upper bound among candidates only if minimum <= 0; otherwise baseline',
         'seed_rule':'SHA256 QREI-gate-20261030:task:phase:environment; phases validation and assessment',
         'scope':'Conditional on fixed empirical assessment banks; independent campaigns sampled with replacement. Fixed campaign-law mixtures only.',
         'planned_validation_campaigns':len(TASKS)*len(ENVIRONMENTS)*max(SIZES),
         'planned_assessment_campaigns':len(TASKS)*len(ENVIRONMENTS)*TEST_N,
         'archive_policy':'All frozen candidate models; independent assessment cost vectors; validation prefix sufficient statistics and cost-array hashes.'}
 p=ROOT/'protocol_gate.json'
 if p.exists():
  if json.loads(p.read_text())['design']!=design:raise RuntimeError('Frozen gate protocol differs')
 else:write_json(p,{'design':design,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'source_sha256':sha(__file__)})
 return design

def freeze():
 (OUT/'models').mkdir(exist_ok=True)
 entries=[]
 for tid in TASKS:
  bank=ROOT/'data/banks'/f'{tid}.npz';meta=json.loads(bank.with_suffix('.json').read_text())
  with np.load(bank,allow_pickle=False) as z:a=z['select_T']
  for name,changes in [('baseline',{}),*CANDIDATES]:
   cfg=dataclasses.replace(Config(),**changes);model=fit_model(a,meta,cfg)
   mode='none' if name=='baseline' else 'selective'
   plan=solve(model,cfg,mode);dest=OUT/'models'/f'{tid}_{name}.npz'
   save_model(dest,model,{mode:plan},cfg)
   entries.append({'task':tid,'policy':name,'mode':mode,'sha256':sha(dest),'bank_sha256':sha(bank)})
 write_json(OUT/'frozen_registry.json',{'models':entries,'all_frozen_before_validation_and_test_campaigns':True,'protocol_sha256':sha(ROOT/'protocol_gate.json')})

def moments(x):
 return {'n':len(x),'mean':float(np.mean(x)),'variance':float(np.var(x,ddof=1)),
         'minimum':float(np.min(x)),'maximum':float(np.max(x))}

def run_task(tid):
 dest=OUT/tid;dest.mkdir(exist_ok=True)
 done=dest/'summary.json'
 if done.exists():return {'task':tid,'status':'already_complete'}
 policies=[]
 for name in ['baseline']+[v[0] for v in CANDIDATES]:
  model,plans,cfg=load_model(OUT/'models'/f'{tid}_{name}.npz')
  mode='none' if name=='baseline' else 'selective'
  policies.append((name,model,plans[mode],cfg,mode))
 with np.load(ROOT/'data/banks'/f'{tid}.npz',allow_pickle=False) as z:bank=z['test_T']
 cfg0=Config();H=int(policies[0][1]['H'])
 losses=np.minimum(bank,H)/H
 eligible=np.asarray(policies[0][1]['feasible'],bool)
 d_max=float(np.ptp(losses[:,eligible,:],axis=1).max())
 det_bound=cfg0.horizon*d_max+(cfg0.horizon-1)*cfg0.switch_cost
 lower=-det_bound;upper=det_bound+cfg0.budget*.01;width=upper-lower
 assert width>0
 validation={};assessment={};environment_records=[]
 for e,(ename,env) in enumerate(ENVIRONMENTS):
  validation[e]={}
  for phase,M in [('validation',max(SIZES)),('assessment',TEST_N)]:
   tape=draw_tape(policies[0][1],cfg0,bank,M,seed(tid,phase,e),env)
   outputs=[]
   for name,model,plan,cfg,mode in policies:
    outputs.append(replay_policy(model,plan,cfg,bank,tape,mode,actual_review_cost=.01,actual_switch_cost=.005))
   costs=np.stack([o['cost'] for o in outputs]);diff=costs[1:]-costs[:1]
   assert diff.min()>=lower-1e-10 and diff.max()<=upper+1e-10
   if phase=='validation':
    for n in SIZES:validation[e][n]=[moments(x[:n]) for x in diff]
   else:
    assessment[e]=[moments(x) for x in diff]
    np.savez_compressed(dest/f'assessment_{ename}.npz',costs=costs,
                        reviews=np.stack([o['reviews'] for o in outputs]).astype(np.uint8))
   environment_records.append({'environment':ename,'phase':phase,'seed':seed(tid,phase,e),'n':M,
       'costs_sha256':hashlib.sha256(costs.tobytes()).hexdigest(),
       'mean_costs':costs.mean(1).tolist(),'mean_reviews':[float(o['reviews'].mean()) for o in outputs],
       'mean_detection_costs':[float(o['detection_cost'].mean()) for o in outputs]})
   del tape,outputs,costs,diff
  print(json.dumps({'task':tid,'environment':ename,'status':'campaigns_complete'}),flush=True)
 alpha=DELTA/(len(TASKS)*len(CANDIDATES)*len(SETS)*len(SIZES)*len(METHODS))
 rows=[];gates=[]
 for setname,envs in SETS.items():
  for n in SIZES:
   for method in METHODS:
    effective_alpha=alpha/len(envs) if method=='empirical_bernstein_entrywise' else alpha
    lam=math.log((1 if method=='hoeffding_iut' else 2)/effective_alpha)
    scores=[]
    for k,(name,_) in enumerate(CANDIDATES):
     entries=[]
     for e in envs:
      m=validation[e][n][k]
      rad=width*math.sqrt(lam/(2*n)) if method=='hoeffding_iut' else math.sqrt(2*m['variance']*lam/n)+7*width*lam/(3*(n-1))
      u=m['mean']+rad;entries.append(u)
      rows.append({'task':tid,'set':setname,'n':n,'method':method,'candidate':name,'environment':ENVIRONMENTS[e][0],
                   'alpha':effective_alpha,'range_width':width,**m,'radius':rad,'upper':u})
     scores.append(max(entries))
    winner=int(np.argmin(scores));chosen=winner if scores[winner]<=0 else -1
    for e in range(len(ENVIRONMENTS)):
     st=assessment[e][chosen] if chosen>=0 else {'mean':0.,'variance':0.,'n':TEST_N}
     gates.append({'task':tid,'schema':tid.rsplit('_',1)[0],'set':setname,'n':n,'method':method,
                   'chosen':'baseline' if chosen<0 else CANDIDATES[chosen][0],
                   'accepted':chosen>=0,'gate_score':scores[winner],
                   'assessment_environment':ENVIRONMENTS[e][0],'within_set':e in envs,
                   'assessment_mean_difference':st['mean'],'assessment_variance_difference':st['variance'],
                   'assessment_n':st['n']})
 pd.DataFrame(rows).to_csv(dest/'bounds.csv',index=False)
 pd.DataFrame(gates).to_csv(dest/'decisions.csv',index=False)
 write_json(done,{'task':tid,'d_max':d_max,'range':[lower,upper],'range_width':width,
                  'validation':validation,'assessment':assessment,'environment_records':environment_records})
 return {'task':tid,'status':'complete'}

def summarize():
 bounds=pd.concat([pd.read_csv(OUT/t/'bounds.csv') for t in TASKS],ignore_index=True)
 decisions=pd.concat([pd.read_csv(OUT/t/'decisions.csv') for t in TASKS],ignore_index=True)
 bounds.to_csv(OUT/'bounds.csv',index=False);decisions.to_csv(OUT/'decisions.csv',index=False)
 rows=[]
 for keys,g in decisions.groupby(['set','n','method','assessment_environment','within_set'],sort=False):
  se=float(np.sqrt((g.assessment_variance_difference/g.assessment_n).sum())/len(g))
  d=float(g.assessment_mean_difference.mean())
  rows.append(dict(zip(['set','n','method','environment','within_set'],keys))|
              {'tasks':len(g),'accepted_tasks':int(g.accepted.sum()),'difference':d,'mc_se':se,
               'mc_low':d-1.95996398454*se,'mc_high':d+1.95996398454*se})
 agg=pd.DataFrame(rows);agg.to_csv(OUT/'summary.csv',index=False)
 original=[]
 for tid in TASKS:
  summary=json.loads((OUT/tid/'summary.json').read_text())
  for e,(ename,_) in enumerate(ENVIRONMENTS):
   for k,(name,_) in enumerate(CANDIDATES):
    original.append({'task':tid,'environment':ename,'candidate':name,**summary['assessment'][str(e)][k]})
 ungated=pd.DataFrame(original);ungated.to_csv(OUT/'ungated.csv',index=False)
 origrows=[]
 for (e,k),g in ungated.groupby(['environment','candidate']):
  se=float(np.sqrt((g.variance/g.n).sum())/len(g));d=float(g['mean'].mean())
  origrows.append({'environment':e,'candidate':k,'difference':d,'mc_se':se,'mc_low':d-1.96*se,'mc_high':d+1.96*se})
 pd.DataFrame(origrows).to_csv(OUT/'ungated_summary.csv',index=False)
 selected=decisions[(decisions.n==max(SIZES))&(decisions.method=='empirical_bernstein_iut')&(decisions.assessment_environment=='nominal')]
 report={'status':'complete','tasks':len(TASKS),'candidates':len(CANDIDATES),'environments':len(ENVIRONMENTS),
         'validation_campaigns':len(TASKS)*len(ENVIRONMENTS)*max(SIZES),'assessment_campaigns':len(TASKS)*len(ENVIRONMENTS)*TEST_N,
         'policy_campaigns':(len(TASKS)*len(ENVIRONMENTS)*(max(SIZES)+TEST_N))*(len(CANDIDATES)+1),
         'delta_simultaneous_all_methods_sets_sizes_tasks_candidates':DELTA,
         'alpha_per_candidate_set_size_method_task':DELTA/(len(TASKS)*len(CANDIDATES)*len(SETS)*len(SIZES)*len(METHODS)),
         'final_iut_acceptance_counts':selected.groupby('set').accepted.sum().to_dict(),
         'final_iut_nominal_performance':agg[(agg.n==max(SIZES))&(agg.method=='empirical_bernstein_iut')&(agg.environment=='nominal')].to_dict('records'),
         'protocol_sha256':sha(ROOT/'protocol_gate.json'),'frozen_registry_sha256':sha(OUT/'frozen_registry.json'),
         'scope':'Confidence conditional on fixed finite input banks. MC assessment intervals describe independent replay campaigns, not unknown field-law error.',
         'source_sha256':{p:sha(ROOT/'code'/p) for p in ['gate_study.py','expanded_replay.py','expanded_kernel.cpp','rl.py']}}
 write_json(OUT/'report.json',report)
 print(json.dumps(report,indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--prepare',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 prepare()
 if not (OUT/'frozen_registry.json').exists():freeze()
 if a.prepare:return
 if (OUT/'report.json').exists() and not a.resume:raise RuntimeError('Completed experiment exists; use --resume')
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(run_task,t) for t in TASKS]
  for f in as_completed(futures):print(json.dumps(f.result()),flush=True)
 summarize()

if __name__=='__main__':main()
