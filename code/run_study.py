"""Fresh replay experiment. Selection models are frozen before test-key access."""
from __future__ import annotations
import argparse,dataclasses,datetime,hashlib,json,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from rl import Config,POLICIES,fit_model,solve_all,save_model,load_model,replay,self_test
from summarize import summarize

ROOT=Path(__file__).resolve().parents[1]
SCHEMAS=['continuous_univariate','binomial_univariate','poisson_univariate','continuous_multivariate','multinomial_multivariate']
TASKS=[f'{s}_{j:03d}' for s in SCHEMAS for j in range(8)]
SENSITIVITIES=[
    {'name':'nominal_subset','changes':{},'environment':{}},
    {'name':'review_cost_0','changes':{'review_cost':0.0},'environment':{}},
    {'name':'review_cost_0p02','changes':{'review_cost':.02},'environment':{}},
    {'name':'review_error_0','changes':{'review_error':0.0},'environment':{}},
    {'name':'review_error_0p4','changes':{'review_error':.4},'environment':{}},
    {'name':'review_missing_0p4','changes':{'review_missing':.4},'environment':{}},
    {'name':'stay_0p5','changes':{'stay':.5},'environment':{}},
    {'name':'stay_0p8','changes':{'stay':.8},'environment':{}},
    {'name':'budget_0','changes':{'budget':0},'environment':{}},
    {'name':'budget_8','changes':{'budget':8},'environment':{}},
    {'name':'actual_stay_0p5_model_0p95','changes':{},'environment':{'stay':.5}},
    {'name':'actual_error_0p4_model_0p1','changes':{},'environment':{'review_error':.4}},
]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def prepare():
    path=ROOT/'protocol.json'
    design={'design':'Fresh reconstruction experiment; old numerical results are not reused.',
            'seed':20261024,'tasks':TASKS,'config':dataclasses.asdict(Config()),
            'policies':POLICIES,'primary_campaigns_per_task':400,
            'outcome_edges_relative_H':[.05,.15,.35,.65,1.0],
            'feedback_timing':'Post-run, before the next chart choice; final-run reviews disabled.',
            'regime_mixture':'.8 first scenario in state0, .8 last in state1; remaining .2 equally across other scenarios',
            'smoothing':'.5 pseudocount per outcome bin conditioned on scenario and chart',
            'periodic_review_episodes':[1,7,13,19],
            'random_review':'Uniform subset of B of the first23 episodes, hidden from action choice; planner hazard min(1,m/(n-1))',
            'primary_contrasts':[['planning_selective_review','planning_no_review'],['planning_selective_review','myopic_no_review'],['planning_selective_review','planning_periodic_review']],
            'bootstrap_resamples':5000,'primary_family_alpha':.05,
            'sensitivity_tasks':[f'{s}_{j:03d}' for s in SCHEMAS for j in range(2)],
            'sensitivity_campaigns_per_task':200,'sensitivity_settings':SENSITIVITIES,
            'case_rule':'Prespecified tasks continuous_multivariate_000 and multinomial_multivariate_000 campaign0; additional descriptive review example is the lexicographically first continuous_multivariate task with any nonmissing requested answer and its lowest qualifying campaign. No cost criterion is used.'}
    if path.exists():
        existing=json.loads(path.read_text())
        if existing['design_specification']!=design:raise RuntimeError('Refusing to alter frozen protocol')
    else:
        path.write_text(json.dumps({'created_utc':utc(),'design_specification':design,
                                    'code_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'code/rl.py',ROOT/'code/summarize.py']}},indent=2)+'\n')
    return path


def valid_npz(path):
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad:raise RuntimeError(f'NPZ CRC failure: {bad}')


def run_setting(output,task_ids,config,campaigns,environment=None,save_episodes=True):
    out=Path(output)
    if out.exists() and any(out.iterdir()):raise RuntimeError(f'Output directory must be new/empty: {out}')
    out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir();(out/'episodes').mkdir()
    (out/'config.json').write_text(json.dumps({'config':dataclasses.asdict(config),'campaigns':campaigns,'environment':environment or {},'task_ids':task_ids},indent=2)+'\n')
    start=time.perf_counter();registry=[]
    # All task selection models and action tables are complete before ANY test_T access.
    for tid in task_ids:
        bank=ROOT/'data/banks'/f'{tid}.npz';meta=json.loads(bank.with_suffix('.json').read_text())
        with np.load(bank,allow_pickle=False) as z:selection=z['select_T']
        model=fit_model(selection,meta,config);plans=solve_all(model,config)
        dest=out/'models'/f'{tid}.npz';save_model(dest,model,plans,config);valid_npz(dest)
        registry.append({'task_id':tid,'model_sha256':sha(dest),'bank_sha256':sha(bank),
                         'selection_replicates':selection.shape[-1],'frozen_utc':utc()})
    (out/'frozen_registry.json').write_text(json.dumps({'frozen_before_test_key_access':True,'models':registry,'utc':utc()},indent=2)+'\n')
    all_campaigns=[];episode_hashes=[]
    for tid in task_ids:
        model,plans,cfg=load_model(out/'models'/f'{tid}.npz')
        meta=json.loads(str(model['meta_json']))
        with np.load(ROOT/'data/banks'/f'{tid}.npz',allow_pickle=False) as z:assessment=z['test_T']
        seed=20261024+int(hashlib.sha256(tid.encode()).hexdigest()[:8],16)
        campaigns_rows,records=replay(model,plans,cfg,assessment,campaigns,seed,environment)
        for row in campaigns_rows:row.update(task_id=tid,schema=meta['schema'],gamma=meta['gamma'])
        all_campaigns.extend(campaigns_rows)
        if save_episodes:
            dest=out/'episodes'/f'{tid}.npz';np.savez_compressed(dest,**records);valid_npz(dest)
            episode_hashes.append({'task_id':tid,'sha256':sha(dest)})
        print(json.dumps({'task':tid,'campaigns':campaigns,'policies':len(POLICIES),'elapsed_seconds':round(time.perf_counter()-start,3)}),flush=True)
    pd.DataFrame(all_campaigns).to_csv(out/'campaigns.csv',index=False)
    report=summarize(out)
    manifest={'created_utc':utc(),'protocol_sha256':sha(ROOT/'protocol.json'),
              'task_count':len(task_ids),'campaigns_per_task':campaigns,'policies':POLICIES,
              'elapsed_seconds':time.perf_counter()-start,'environment':environment or {},
              'episode_archives':episode_hashes,'frozen_registry_sha256':sha(out/'frozen_registry.json'),
              'campaigns_sha256':sha(out/'campaigns.csv'),'core_sha256':sha(ROOT/'code/rl.py'),
              'feedback_evidence':'Simulated response channel only; no human-participant trial.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return report


def export_cases(primary):
    out=Path(primary);dest=ROOT/'results/cases';dest.mkdir(exist_ok=True)
    choices=[('continuous_multivariate_000',0,'prespecified_continuous'),('multinomial_multivariate_000',0,'prespecified_attribute')]
    extra=None
    for tid in sorted(t for t in TASKS if t.startswith('continuous_multivariate')):
        with np.load(out/'episodes'/f'{tid}.npz') as z:
            ip=POLICIES.index('planning_selective_review'); valid=z['query'][ip]&(z['answer'][ip]>=0)&(z['answer'][ip]<4)
            if valid.any():
                campaign=int(np.flatnonzero(valid.any(axis=1))[0]);extra=(tid,campaign,'descriptive_feedback');break
    if extra:choices.append(extra)
    info=[]
    for tid,campaign,label in choices:
        meta=json.loads((ROOT/'data/banks'/f'{tid}.json').read_text())
        with np.load(out/'episodes'/f'{tid}.npz') as z:
            rows=[]
            for ip,policy in enumerate(POLICIES):
                for k in range(Config().horizon):
                    c=int(z['chart'][ip,campaign,k]);y=int(z['answer'][ip,campaign,k]);q=bool(z['query'][ip,campaign,k])
                    row={'task_id':tid,'campaign':campaign,'policy':policy,'episode':k+1,
                         'chart':meta['chart_names'][c],'T':int(z['T'][ip,campaign,k]),
                         'outcome_bin':int(z['outcome'][ip,campaign,k]),'query':q,
                         'answer':meta['scenarios'][y] if q and 0<=y<4 else ('missing' if q else 'not_requested'),
                         'prior':float(z['b_prior'][ip,campaign,k]),'posterior':float(z['b_posterior'][ip,campaign,k]),
                         'next_belief':float(z['b_next'][ip,campaign,k]),'query_advantage':float(z['advantage'][ip,campaign,k]),
                         'remaining_budget':int(z['remaining_budget'][ip,campaign,k]),
                         'loss':float(z['loss'][ip,campaign,k]),'switched':bool(z['switch'][ip,campaign,k]),
                         'simulation_regime':int(z['regime'][campaign,k]),'simulation_scenario':meta['scenarios'][int(z['scenario'][campaign,k])]}
                    rows.append(row)
            pd.DataFrame(rows).to_csv(dest/f'{label}.csv',index=False)
        campaigns=pd.read_csv(out/'campaigns.csv')
        costs=campaigns[(campaigns.task_id==tid)&(campaigns.campaign==campaign)]
        costs.to_csv(dest/f'{label}_costs.csv',index=False)
        info.append({'label':label,'task_id':tid,'campaign':campaign,'selection':'prespecified' if label.startswith('prespecified') else 'post-primary descriptive, no performance criterion'})
    (dest/'case_selection.json').write_text(json.dumps(info,indent=2)+'\n')


def run_sensitivities():
    dest=ROOT/'results/rl_sensitivity';dest.mkdir(exist_ok=True)
    tasks=[f'{s}_{j:03d}' for s in SCHEMAS for j in range(2)]
    rows=[];contrasts=[]
    for spec in SENSITIVITIES:
        cfg=dataclasses.replace(Config(),**spec['changes'])
        r=run_setting(dest/spec['name'],tasks,cfg,200,spec['environment'],save_episodes=False)
        for row in r['policies']:rows.append({'setting':spec['name'],**row})
        for row in r['contrasts']:contrasts.append({'setting':spec['name'],**row})
    pd.DataFrame(rows).to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(dest/'contrasts.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--primary',action='store_true');p.add_argument('--sensitivities',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--output')
    a=p.parse_args();prepare()
    if a.self_test:
        result=self_test();(ROOT/'audit/rl_self_test.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    if a.primary:
        out=Path(a.output) if a.output else ROOT/'results/rl_primary'
        run_setting(out,TASKS,Config(),400);export_cases(out)
    if a.sensitivities:run_sensitivities()
    if a.prepare:print(json.dumps({'protocol':str(ROOT/'protocol.json'),'sha256':sha(ROOT/'protocol.json')}))


if __name__=='__main__':main()
