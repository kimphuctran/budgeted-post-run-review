"""Prespecified factorial and misspecification extension of the frozen study.

Usage: python code/expanded_study.py --run
The original protocol, banks and primary/sensitivity results are not modified.
"""
from __future__ import annotations
import argparse, dataclasses, datetime, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from rl import Config, fit_model, solve, canonical_hash
from expanded_replay import draw_tape, replay_policy, factorized_model, self_test

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/expanded'
SCHEMAS=['continuous_univariate','binomial_univariate','poisson_univariate','continuous_multivariate','multinomial_multivariate']
TASKS=[f'{s}_{j:03d}' for s in SCHEMAS for j in range(8)]
SUBTASKS=[f'{s}_{j:03d}' for s in SCHEMAS for j in range(2)]
POLICIES=['planning_no_review','selective_joint','periodic_joint','selective_factorized']
PAIRS=[('selective_joint','planning_no_review'),('selective_joint','periodic_joint'),('selective_joint','selective_factorized')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def seed_for(group,setting,task):
    return int.from_bytes(hashlib.sha256(f'QREI-expansion-20261030:{group}:{setting}:{task}'.encode()).digest()[:8],'little')

def matched_settings():
    return [{'name':f'p{p:g}_e{e:g}_c{c:g}',
             'config':{'stay':p,'review_error':e,'review_cost':c},'environment':{},
             'persistence':p,'error':e,'charge':c}
            for p in [.5,.8,.95] for e in [.1,.4,.75] for c in [0.,.01,.03]]

def stress_settings():
    return [
        {'name':'nominal','environment':{}},
        {'name':'persistence_0p5','environment':{'stay':.5}},
        {'name':'persistence_0p8','environment':{'stay':.8}},
        {'name':'persistence_0p99','environment':{'stay':.99}},
        {'name':'response_error_0p4','environment':{'review_error':.4}},
        {'name':'response_error_0p75','environment':{'review_error':.75}},
        {'name':'missing_0p5','environment':{'review_missing':.5}},
        {'name':'all_missing','environment':{'review_missing':1.}},
        {'name':'biased_errors','environment':{'review_error':.4,'biased_error':True}},
        {'name':'scenario_missing','environment':{'scenario_missing':[0.,.2,.6,.9]}},
        {'name':'persistence_break','environment':{'stay':[.95]*12+[.5]*12}},
        {'name':'response_degradation','environment':{'review_error':[.1]*12+[.75]*12}},
    ]

def specification():
    return {'study':'Prospective supplementary factorial and misspecification replay',
            'date':'2026-10-30','matched_settings':matched_settings(),'matched_tasks':SUBTASKS,
            'stress_settings':stress_settings(),'stress_tasks':TASKS,
            'campaigns_per_task_setting':1000,'policies':POLICIES,'contrasts':PAIRS,
            'default_config':dataclasses.asdict(Config()),'query_tie_tolerance':1e-12,
            'seed_rule':'first 8 SHA256 bytes, little endian, of QREI-expansion-20261030:{group}:{setting}:{task}',
            'bank_source':'Existing independent assessment arrays; all extension estimates condition on these fixed banks.',
            'independence':'Fresh independent campaign tapes, independent across task-setting cells; paired across policies.',
            'freeze':'All model/action-table hashes are written before extension campaign replay; deterministic selection-only rebuilds must match.',
            'engineering_benchmark':'One existing-bank timing run on multinomial_multivariate_000 with seed87124 preceded protocol recording; it is excluded and did not change the specified grid.',
            'factorized_ablation':'Replace sum_s w(z,s) P(o|s,c) R(y|s) with P(o|z,c) sum_s w(z,s) R(y|s); refit no data.',
            'uncertainty':'Paired normal campaign Monte Carlo intervals conditional on fixed banks and models; Bonferroni intervals across all 117 reported setting-level cost contrasts. Task bootstrap is descriptive.',
            'brier':'Mean per-run squared error of post-outcome/post-response regime probability; differs in information acquired, not a causal human-accuracy estimate.',
            'negative_controls':'Matched persistence .5 or response error .75 supplies no useful inter-run feedback; positive-cost controls must not request review.',
            'invalid_models_retained':'All stress laws are evaluated without tuning the nominal planner or retrospectively replacing difficult cells.'}

def prepare():
    path=ROOT/'protocol_expanded.json';spec=specification()
    if path.exists():
        old=json.loads(path.read_text())
        if old['specification']!=spec:raise RuntimeError('Frozen extension specification differs')
    else:
        write_json(path,{'created_utc':utc(),'specification':spec,
                         'source_sha256':{n:sha(ROOT/'code'/n) for n in ['expanded_study.py','expanded_replay.py','expanded_kernel.cpp','rl.py']}})
    return path

def load_selection(tid):
    p=ROOT/'data/banks'/f'{tid}.npz';meta=json.loads(p.with_suffix('.json').read_text())
    with np.load(p,allow_pickle=False) as z:selection=z['select_T']
    return selection,meta

def fit_policies(tid,cfg):
    selection,meta=load_selection(tid)
    model=fit_model(selection,meta,cfg);factor=factorized_model(model)
    return [('planning_no_review',model,solve(model,cfg,'none'),'none'),
            ('selective_joint',model,solve(model,cfg,'selective'),'selective'),
            ('periodic_joint',model,solve(model,cfg,'periodic'),'periodic'),
            ('selective_factorized',factor,solve(factor,cfg,'selective'),'selective')],meta

def policy_fingerprint(policies,cfg):
    h=hashlib.sha256(json.dumps(dataclasses.asdict(cfg),sort_keys=True).encode())
    for name,model,plan,mode in policies:
        h.update(name.encode());h.update(mode.encode())
        for key in ['O','K','cost','feasible']:
            a=np.ascontiguousarray(model[key]);h.update(key.encode());h.update(a.tobytes())
        for key in ['V','Q']:h.update(key.encode());h.update(np.ascontiguousarray(plan[key]).tobytes())
    return h.hexdigest()

def freeze():
    path=OUT/'frozen_registry.json'
    if path.exists():return json.loads(path.read_text())
    rows=[]
    for spec in matched_settings():
        cfg=dataclasses.replace(Config(),**spec['config'])
        for tid in SUBTASKS:
            policies,_=fit_policies(tid,cfg)
            rows.append({'group':'matched','setting':spec['name'],'task_id':tid,
                         'policy_sha256':policy_fingerprint(policies,cfg),
                         'bank_sha256':sha(ROOT/'data/banks'/f'{tid}.npz')})
    for tid in TASKS:
        policies,_=fit_policies(tid,Config())
        rows.append({'group':'stress','setting':'nominal_frozen','task_id':tid,
                     'policy_sha256':policy_fingerprint(policies,Config()),
                     'bank_sha256':sha(ROOT/'data/banks'/f'{tid}.npz')})
    registry={'created_utc':utc(),'protocol_sha256':sha(ROOT/'protocol_expanded.json'),
              'freeze_before_extension_replay':True,'rows':rows}
    write_json(path,registry);return registry

def evaluate_cell(group,spec,tid,policies,meta,cfg):
    dest=OUT/'campaigns'/group/f'{spec["name"]}__{tid}.npz'
    if dest.exists():return
    with np.load(ROOT/'data/banks'/f'{tid}.npz',allow_pickle=False) as z:test=z['test_T']
    tape=draw_tape(policies[0][1],cfg,test,1000,seed_for(group,spec['name'],tid),spec['environment'])
    values=[]
    for name,model,plan,mode in policies:
        values.append(replay_policy(model,plan,cfg,test,tape,mode))
    payload={key:np.stack([v[key] for v in values]) for key in ['cost','detection_cost','reviews','switches','brier']}
    payload['reviews']=payload['reviews'].astype(np.int8);payload['switches']=payload['switches'].astype(np.int8)
    payload.update(policy_names=np.array(POLICIES),task_id=np.array(tid),setting=np.array(spec['name']),
                   group=np.array(group),seed=np.array(seed_for(group,spec['name'],tid),np.uint64),
                   schema=np.array(meta['schema']),gamma=np.array(meta['gamma']))
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**payload)

def run():
    start=time.perf_counter();prepare();OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'kernel_verification.json',self_test());registry=freeze()
    lookup={(r['group'],r['setting'],r['task_id']):r for r in registry['rows']}
    for spec in matched_settings():
        cfg=dataclasses.replace(Config(),**spec['config'])
        for tid in SUBTASKS:
            policies,meta=fit_policies(tid,cfg)
            assert policy_fingerprint(policies,cfg)==lookup[('matched',spec['name'],tid)]['policy_sha256']
            evaluate_cell('matched',spec,tid,policies,meta,cfg)
        print(json.dumps({'group':'matched','setting':spec['name'],'elapsed_seconds':round(time.perf_counter()-start,2)}),flush=True)
    for tid in TASKS:
        policies,meta=fit_policies(tid,Config())
        assert policy_fingerprint(policies,Config())==lookup[('stress','nominal_frozen',tid)]['policy_sha256']
        for spec in stress_settings():evaluate_cell('stress',spec,tid,policies,meta,Config())
        print(json.dumps({'group':'stress','task':tid,'elapsed_seconds':round(time.perf_counter()-start,2)}),flush=True)
    summarize()
    write_json(OUT/'manifest.json',{'created_utc':utc(),'protocol_sha256':sha(ROOT/'protocol_expanded.json'),
               'frozen_registry_sha256':sha(OUT/'frozen_registry.json'),'elapsed_seconds':time.perf_counter()-start,
               'campaign_cells':750,'independent_campaign_tapes':750000,'policy_campaigns':3000000,'policy_run_evaluations':72000000,
               'campaign_hashes':{str(p.relative_to(OUT)):sha(p) for p in sorted((OUT/'campaigns').rglob('*.npz'))},
               'source_sha256':{n:sha(ROOT/'code'/n) for n in ['expanded_study.py','expanded_replay.py','expanded_kernel.cpp']}})

def summarize():
    task_rows=[];contrast_rows=[];negative=[]
    for group,settings,tasks in [('matched',matched_settings(),SUBTASKS),('stress',stress_settings(),TASKS)]:
        for spec in settings:
            diffs={pair:[] for pair in PAIRS};briers=[]
            for tid in tasks:
                p=OUT/'campaigns'/group/f'{spec["name"]}__{tid}.npz'
                with np.load(p,allow_pickle=False) as z:
                    vals={key:z[key] for key in ['cost','detection_cost','reviews','switches','brier']}
                    schema=str(z['schema']);gamma=int(z['gamma'])
                for ip,policy in enumerate(POLICIES):
                    task_rows.append({'group':group,'setting':spec['name'],'task_id':tid,'schema':schema,'gamma':gamma,
                                      'policy':policy,**{k:float(a[ip].mean()) for k,a in vals.items()}})
                for pair in PAIRS:
                    a,b=[POLICIES.index(p) for p in pair];diffs[pair].append(vals['cost'][a]-vals['cost'][b])
                briers.append(vals['brier'][1]-vals['brier'][3])
                if group=='matched' and (spec['persistence']==.5 or spec['error']==.75):
                    negative.append({'setting':spec['name'],'task_id':tid,'selective_requests':int(vals['reviews'][1].sum()),
                                     'max_abs_cost_difference':float(np.max(np.abs(vals['cost'][1]-vals['cost'][0])))})
            for pair,data in diffs.items():
                a=np.stack(data);means=a.mean(axis=1);estimate=float(means.mean())
                se=float(np.sqrt(a.var(axis=1,ddof=1).sum()/a.shape[1])/len(tasks))
                boot_rng=np.random.default_rng(seed_for('bootstrap',spec['name'],'-'.join(pair)))
                boot=boot_rng.choice(means,size=(5000,len(tasks)),replace=True).mean(axis=1)
                zfam=norm.ppf(1-.05/(2*117))
                contrast_rows.append({'group':group,'setting':spec['name'],'policy':pair[0],'comparator':pair[1],
                    'tasks':len(tasks),'campaigns_per_task':1000,'estimate':estimate,'mc_se':se,
                    'mc95_low':estimate-1.959963984540054*se,'mc95_high':estimate+1.959963984540054*se,
                    'family95_low':estimate-zfam*se,'family95_high':estimate+zfam*se,
                    'task_bootstrap95_low':float(np.quantile(boot,.025)),'task_bootstrap95_high':float(np.quantile(boot,.975)),
                    'tasks_better':int((means < -1e-12).sum()),'tasks_tied':int((np.abs(means)<=1e-12).sum()),'tasks_worse':int((means>1e-12).sum()),
                    **{k:spec[k] for k in ['persistence','error','charge'] if k in spec}})
    task=pd.DataFrame(task_rows);contr=pd.DataFrame(contrast_rows)
    task.to_csv(OUT/'task_means.csv',index=False);contr.to_csv(OUT/'contrasts.csv',index=False)
    task.groupby(['group','setting','policy'],sort=False)[['cost','detection_cost','reviews','switches','brier']].mean().reset_index().to_csv(OUT/'summary.csv',index=False)
    task.groupby(['group','setting','schema','policy'],sort=False)[['cost','detection_cost','reviews','switches','brier']].mean().reset_index().to_csv(OUT/'schema_summary.csv',index=False)
    write_json(OUT/'negative_controls.json',{'cells':negative,'all_zero_requests':all(r['selective_requests']==0 for r in negative),
                'all_equal_no_review_costs':all(r['max_abs_cost_difference']==0 for r in negative)})
    write_json(OUT/'summary.json',{'task_setting_cells':750,'matched_settings':27,'stress_settings':12,'policies':POLICIES,
               'contrasts':contrast_rows,'uncertainty':'Conditional campaign Monte Carlo; finite assessment banks and frozen outcome models. 117 cost contrasts use Bonferroni normal intervals; those intervals are asymptotic, not the finite-sample validation certificates in the separate gate experiment.',
               'human_evidence':'Simulated response channels only.'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--prepare',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.run:run()
    elif a.summarize:summarize()
    elif a.prepare:print(prepare())
    else:p.print_help()
