"""Add automatic posterior to the prespecified worked-case presentation."""
from __future__ import annotations
import datetime,json
from pathlib import Path
import numpy as np
import pandas as pd
from rl import POLICIES,load_model,automatic_posterior,reviewed_posterior,predict

ROOT=Path(__file__).resolve().parents[1]
PRIMARY=ROOT/'results/rl_primary';DEST=ROOT/'results/cases'


def main():
    cases=json.loads((DEST/'case_selection.json').read_text())
    for spec in cases:
        tid,i,label=spec['task_id'],spec['campaign'],spec['label']
        model,plans,cfg=load_model(PRIMARY/'models'/f'{tid}.npz');meta=json.loads(str(model['meta_json']))
        rows=[]
        with np.load(PRIMARY/'episodes'/f'{tid}.npz') as z:
            for ip,policy in enumerate(POLICIES):
                b=cfg.initial_belief
                for k in range(cfg.horizon):
                    c=int(z['chart'][ip,i,k]);o=int(z['outcome'][ip,i,k]);y=int(z['answer'][ip,i,k]);q=bool(z['query'][ip,i,k])
                    if policy=='regime_oracle':b=float(z['regime'][i,k])
                    a=float(automatic_posterior(model,b,c,o));gain=float(z['advantage'][ip,i,k])
                    post=float(reviewed_posterior(model,b,c,o,y)) if q else a
                    bn=float(predict(post,cfg.stay))
                    if abs(post-float(z['b_posterior'][ip,i,k]))>1e-6:raise AssertionError('Filter replay mismatch')
                    rows.append({'task_id':tid,'campaign':i,'policy':policy,'episode':k+1,'chart_id':c,'chart':meta['chart_names'][c],
                        'T':int(z['T'][ip,i,k]),'outcome_bin':o,'query':q,
                        'answer':meta['scenarios'][y] if q and 0<=y<4 else ('missing' if q else 'not_requested'),
                        'prior':b,'automatic_posterior':a,'posterior':post,
                        'next_belief':bn,'query_advantage':gain if np.isfinite(gain) else None,
                        'marginal_likelihood0':float(model['O'][c,o,0]),'marginal_likelihood1':float(model['O'][c,o,1]),
                        'joint_likelihood0':float(model['K'][c,o,y,0]) if q else None,
                        'joint_likelihood1':float(model['K'][c,o,y,1]) if q else None,
                        'remaining_budget':int(z['remaining_budget'][ip,i,k]),'loss':min(int(z['T'][ip,i,k]),int(model['H']))/int(model['H']),
                        'switched':bool(z['switch'][ip,i,k]),'simulation_regime':int(z['regime'][i,k]),
                        'simulation_scenario':meta['scenarios'][int(z['scenario'][i,k])]})
                    b=bn
        pd.DataFrame(rows).to_csv(DEST/f'{label}.csv',index=False)
        allcost=pd.read_csv(PRIMARY/'campaigns.csv')
        allcost[(allcost.task_id==tid)&(allcost.campaign==i)].to_csv(DEST/f'{label}_costs.csv',index=False)
    print(json.dumps({'status':'prespecified case tables enriched','cases':cases},indent=2))


if __name__=='__main__':main()
