"""Independent raw-path/model refreshes at fixed certified chart settings.

The eight outer replications per schema refit the empirical RL outcome model
on fresh paths and evaluate it on fresh independent paths. Chart reference
fits, thresholds and null certificates remain the original frozen objects.
"""
from __future__ import annotations
import argparse, dataclasses, datetime, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from charts import task_from_id, rng_for, generate_paths, score_paths, run_lengths, model_fingerprint
from rl import Config, fit_model, solve
from expanded_replay import draw_tape, replay_policy, factorized_model
from expanded_study import policy_fingerprint, POLICIES, PAIRS, SCHEMAS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/refresh'
TASKS=[s+'_000' for s in SCHEMAS]
REPLICATIONS=8
SETTINGS=[{'name':'nominal','environment':{}},
          {'name':'persistence_0p5','environment':{'stay':.5}}]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def seed_for(tid,rep,setting):
    return int.from_bytes(hashlib.sha256(f'QREI-refresh-20261030:{tid}:{rep}:{setting}'.encode()).digest()[:8],'little')

def prepare():
    spec={'tasks':TASKS,'outer_replications_per_task':8,'alternative_scenarios':4,
          'selection_paths_per_scenario':384,'assessment_paths_per_scenario':768,
          'raw_path_horizon':300,'path_generation_chunk_size':256,
          'original_reference_models_and_thresholds':'Frozen and reused exactly, including original null certificates; no fresh calibration or null certification.',
          'selection_rng_phase':'2000+2*rep, rep in 0,...,7; existing charts.rng_for includes original seed, schema, task index and scenario',
          'assessment_rng_phase':'2001+2*rep',
          'model_freeze':'Each selection model and complete policy-table hash is recorded before its independent raw assessment paths are generated.',
          'settings':SETTINGS,'campaigns_per_replication_setting':1000,'policies':POLICIES,'contrasts':PAIRS,
          'config':dataclasses.asdict(Config()),'query_tie_tolerance':1e-12,
          'campaign_seed':'first8SHA256bytes little endian of QREI-refresh-20261030:{task}:{rep}:{setting}',
          'uncertainty':'Equal weight on five fixed schema tasks. Independent outer-replication means vary empirical outcome fitting, raw assessment banks and campaign replay. Welch-Satterthwaite t intervals approximate this outer uncertainty; separately report conditional campaign MC standard error. Stratified outer bootstrap resamples8replicates within each fixed task.',
          'claims_excluded':'Does not include threshold/reference-fit uncertainty, new data-generating laws, human subjects or between-industrial-site generalization.'}
    path=ROOT/'protocol_refresh.json'
    if path.exists():
        if json.loads(path.read_text())['specification']!=spec:raise RuntimeError('Frozen refresh protocol differs')
    else:write_json(path,{'created_utc':utc(),'specification':spec,
              'source_sha256':{n:sha(ROOT/'code'/n) for n in ['refresh_study.py','expanded_replay.py','expanded_kernel.cpp','charts.py','rl.py']}})
    return path

def run_outer(tid,rep):
    start=time.perf_counter();dest=OUT/'replications'/f'{tid}_r{rep:02d}'
    completion=dest/'manifest.json'
    if completion.exists():return json.loads(completion.read_text())
    dest.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/banks'/f'{tid}.npz';meta=json.loads(source.with_suffix('.json').read_text())
    task=task_from_id(tid);H=int(meta['H']);cfg=Config()
    with np.load(source,allow_pickle=False) as z:
        frozen={k[len('model_'):]:z[k] for k in z.files if k.startswith('model_')}
        limits=z['thresholds']
    assert model_fingerprint(frozen)==meta['model_sha256']
    assert np.array_equal(limits,meta['thresholds'])
    def generate(phase,n):
        all_s=[]
        for scenario in range(4):
            rng=rng_for(task,phase,scenario);pieces=[]
            for offset in range(0,n,256):
                x=generate_paths(task,min(256,n-offset),H,rng,scenario)
                pieces.append(run_lengths(score_paths(task,frozen,x),limits))
            all_s.append(np.concatenate(pieces,axis=1))
        return np.stack(all_s)
    select=generate(2000+2*rep,384)
    model=fit_model(select,meta,cfg);factor=factorized_model(model)
    policies=[('planning_no_review',model,solve(model,cfg,'none'),'none'),
              ('selective_joint',model,solve(model,cfg,'selective'),'selective'),
              ('periodic_joint',model,solve(model,cfg,'periodic'),'periodic'),
              ('selective_factorized',factor,solve(factor,cfg,'selective'),'selective')]
    fingerprint=policy_fingerprint(policies,cfg)
    write_json(dest/'frozen_model.json',{'created_utc':utc(),'task':tid,'replication':rep,
               'source_bank_sha256':sha(source),'chart_reference_sha256':model_fingerprint(frozen),
               'policy_sha256':fingerprint,'selection_array_sha256':hashlib.sha256(select.tobytes()).hexdigest(),
               'frozen_before_assessment_generation':True})
    test=generate(2001+2*rep,768)
    np.savez_compressed(dest/'fresh_banks.npz',select_T=select,test_T=test,thresholds=limits)
    for setting in SETTINGS:
        tape=draw_tape(model,cfg,test,1000,seed_for(tid,rep,setting['name']),setting['environment'])
        vals=[replay_policy(m,p,cfg,test,tape,mode) for name,m,p,mode in policies]
        payload={key:np.stack([v[key] for v in vals]) for key in ['cost','detection_cost','reviews','switches','brier']}
        for key in ['reviews','switches']:payload[key]=payload[key].astype(np.int8)
        payload['policy_names']=np.array(POLICIES)
        np.savez_compressed(dest/f'{setting["name"]}.npz',**payload)
    info={'task':tid,'replication':rep,'complete_utc':utc(),'policy_sha256':fingerprint,
          'fresh_bank_sha256':sha(dest/'fresh_banks.npz'),'elapsed_seconds':time.perf_counter()-start,
          'frozen_model_sha256':sha(dest/'frozen_model.json'),
          'assessment_settings':{s['name']:sha(dest/f'{s["name"]}.npz') for s in SETTINGS}}
    write_json(completion,info);return info

def summarize():
    rows=[];pair_rows=[]
    for tid in TASKS:
        schema=tid.rsplit('_',1)[0]
        for rep in range(REPLICATIONS):
            dest=OUT/'replications'/f'{tid}_r{rep:02d}'
            for setting in SETTINGS:
                with np.load(dest/f'{setting["name"]}.npz',allow_pickle=False) as z:
                    vals={k:z[k] for k in ['cost','detection_cost','reviews','switches','brier']}
                for ip,name in enumerate(POLICIES):
                    rows.append({'task_id':tid,'schema':schema,'replication':rep,'setting':setting['name'],'policy':name,
                                 **{k:float(v[ip].mean()) for k,v in vals.items()}})
                for name,base in PAIRS:
                    a,b=POLICIES.index(name),POLICIES.index(base);d=vals['cost'][a]-vals['cost'][b]
                    pair_rows.append({'task_id':tid,'schema':schema,'replication':rep,'setting':setting['name'],
                                      'policy':name,'comparator':base,'estimate':float(d.mean()),
                                      'conditional_mc_var_mean':float(d.var(ddof=1)/len(d))})
    df=pd.DataFrame(rows);pairs=pd.DataFrame(pair_rows)
    df.to_csv(OUT/'replicate_means.csv',index=False);pairs.to_csv(OUT/'replicate_contrasts.csv',index=False)
    df.groupby(['setting','policy'],sort=False)[['cost','detection_cost','reviews','switches','brier']].mean().reset_index().to_csv(OUT/'summary.csv',index=False)
    aggregate=[];schema_rows=[]
    for setting in SETTINGS:
        for name,base in PAIRS:
            x=pairs[(pairs.setting==setting['name'])&(pairs.policy==name)&(pairs.comparator==base)]
            means=x.pivot(index='task_id',columns='replication',values='estimate').reindex(TASKS).to_numpy()
            est=float(means.mean());variance_parts=means.var(axis=1,ddof=1)/REPLICATIONS/len(TASKS)**2
            outer_se=float(np.sqrt(variance_parts.sum()))
            dof=float(variance_parts.sum()**2/np.sum(variance_parts**2/(REPLICATIONS-1))) if outer_se else float('inf')
            quant=float(student_t.ppf(.975,dof))
            rng=np.random.default_rng(seed_for('bootstrap',0,setting['name']+name+base))
            boot=np.stack([rng.choice(means[j],size=(5000,REPLICATIONS),replace=True).mean(axis=1) for j in range(len(TASKS))]).mean(axis=0)
            mcse=float(np.sqrt(x.conditional_mc_var_mean.sum())/len(x))
            aggregate.append({'setting':setting['name'],'policy':name,'comparator':base,'estimate':est,
                              'outer_standard_error':outer_se,'outer_t_df':dof,'outer95_low':est-quant*outer_se,'outer95_high':est+quant*outer_se,
                              'outer_bootstrap95_low':float(np.quantile(boot,.025)),'outer_bootstrap95_high':float(np.quantile(boot,.975)),
                              'conditional_mc_se':mcse,'schema_tasks':5,'outer_replications_per_task':8,'campaigns_per_cell':1000})
            for i,tid in enumerate(TASKS):
                m=float(means[i].mean());se=float(means[i].std(ddof=1)/np.sqrt(REPLICATIONS));q=student_t.ppf(.975,REPLICATIONS-1)
                schema_rows.append({'setting':setting['name'],'task_id':tid,'policy':name,'comparator':base,'estimate':m,'outer_se':se,
                                    'outer95_low':m-q*se,'outer95_high':m+q*se,'outer_replications':8,
                                    'replications_better':int((means[i]<-1e-12).sum()),'replications_tied':int((np.abs(means[i])<=1e-12).sum()),'replications_worse':int((means[i]>1e-12).sum())})
    pd.DataFrame(aggregate).to_csv(OUT/'contrasts.csv',index=False);pd.DataFrame(schema_rows).to_csv(OUT/'schema_contrasts.csv',index=False)
    write_json(OUT/'summary.json',{'contrasts':aggregate,'scope':'Independent fresh raw paths and RL empirical-model fits, conditional on fixed charts, reference fits, thresholds, null certificates, finite five-task design and specified response laws. Outer t intervals are approximate and include conditional campaign Monte Carlo; no multiple-comparison adjustment. No human/industrial population claims.'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.summarize:summarize();return
    prepare();start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);completed=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(run_outer,tid,rep):(tid,rep) for tid in TASKS for rep in range(REPLICATIONS)}
        for f in as_completed(futures):
            result=f.result();completed.append(result)
            print(json.dumps({'task':result['task'],'replication':result['replication'],'seconds':round(result['elapsed_seconds'],2),'completed':len(completed)}),flush=True)
    summarize()
    write_json(OUT/'manifest.json',{'completed_utc':utc(),'elapsed_seconds':time.perf_counter()-start,
               'protocol_sha256':sha(ROOT/'protocol_refresh.json'),'outer_replications':40,
               'new_underlying_alternative_paths':40*4*(384+768),'new_observation_vectors':40*4*(384+768)*300,
               'task_replication_environment_cells':80,'campaign_tapes':80000,'policy_campaigns':320000,'policy_run_evaluations':7680000,
               'replications':sorted(completed,key=lambda x:(x['task'],x['replication']))})

if __name__=='__main__':main()
