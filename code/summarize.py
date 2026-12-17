"""Separate conditional replay Monte Carlo error from descriptive task variation."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from rl import POLICIES


def summarize(run_dir,bootstrap=5000):
    root=Path(run_dir)
    df=pd.read_csv(root/'campaigns.csv')
    tasks=df.groupby(['task_id','schema','gamma','policy'],sort=True)[['cost','detection_cost','review_cost','switch_cost','reviews','switches']].mean().reset_index()
    tasks.to_csv(root/'task_means.csv',index=False)
    total=tasks.groupby('policy')[['cost','detection_cost','review_cost','switch_cost','reviews','switches']].mean().reindex(POLICIES).reset_index()
    total.to_csv(root/'summary.csv',index=False)
    byschema=tasks.groupby(['schema','policy'])[['cost','detection_cost','review_cost','switch_cost','reviews','switches']].mean().reset_index()
    byschema.to_csv(root/'schema_summary.csv',index=False)
    all_pairs=[('planning_selective_review','planning_no_review'),
               ('planning_selective_review','myopic_no_review'),
               ('planning_selective_review','planning_periodic_review'),
               ('planning_periodic_review','myopic_periodic_review')]
    rows=[]
    for idx,(a,b) in enumerate(all_pairs):
        p=df[df.policy.isin([a,b])].pivot(index=['task_id','campaign'],columns='policy',values='cost')
        d=p[a]-p[b];means=d.groupby(level=0).mean();variances=d.groupby(level=0).var(ddof=1);counts=d.groupby(level=0).size()
        estimate=float(means.mean());se=float(np.sqrt((variances/counts).sum())/len(means))
        rng=np.random.default_rng(2026102407+idx)
        boot=rng.choice(means.to_numpy(),size=(bootstrap,len(means)),replace=True).mean(axis=1)
        r={'policy':a,'comparator':b,'estimate':estimate,'tasks':len(means),'campaigns_per_task_min':int(counts.min()),
           'conditional_mc_se':se,'mc95_low':estimate-norm.ppf(.975)*se,'mc95_high':estimate+norm.ppf(.975)*se,
           'task_bootstrap95_low':float(np.quantile(boot,.025)),'task_bootstrap95_high':float(np.quantile(boot,.975)),
           'tasks_better':int((means < -1e-12).sum()),'tasks_tied':int((np.abs(means)<=1e-12).sum()),'tasks_worse':int((means>1e-12).sum()),
           'primary_comparison':idx<3}
        if idx<3:
            alpha=.05/3
            r.update({'mc_family_low':estimate-norm.ppf(1-alpha/2)*se,'mc_family_high':estimate+norm.ppf(1-alpha/2)*se,
                      'task_bootstrap_family_low':float(np.quantile(boot,alpha/2)),
                      'task_bootstrap_family_high':float(np.quantile(boot,1-alpha/2))})
        rows.append(r)
    pd.DataFrame(rows).to_csv(root/'contrasts.csv',index=False)
    report={'policies':total.to_dict(orient='records'),'contrasts':rows,'n_tasks':int(tasks.task_id.nunique()),
            'n_campaign_rows':len(df),'bootstrap_resamples':bootstrap,
            'uncertainty_scope':'Monte Carlo intervals condition on the frozen banks, fitted models, specified regime/response laws and costs. Task bootstrap is descriptive resampling of the finite supplied task collection; neither includes bank/model estimation uncertainty or human/field generalization.'}
    (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_dir');args=parser.parse_args()
    r=summarize(args.run_dir)
    print(json.dumps({'tasks':r['n_tasks'],'status':'summarized'}))
