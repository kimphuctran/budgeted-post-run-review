"""Audit stored replay artifacts without rerunning a performance experiment."""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from rl import POLICIES

ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text());ph=sha(ROOT/'protocol.json')
    code={k:sha(ROOT/'code'/k)==v for k,v in protocol['code_sha256'].items()}
    assert all(code.values()),'A protocol-pinned numerical source changed'
    runs=[ROOT/'results/rl_primary']+sorted((ROOT/'results/rl_sensitivity').glob('*/'))
    counts={'models':0,'episodes':0,'banks_sha256_checks':0,'campaign_rows':0,'policy_episodes':0,'npz_crc_checks':0}
    details=[]
    for run in runs:
        manifest=json.loads((run/'manifest.json').read_text());registry=json.loads((run/'frozen_registry.json').read_text())
        assert manifest['protocol_sha256']==ph
        assert manifest['core_sha256']==sha(ROOT/'code/rl.py')
        assert manifest['frozen_registry_sha256']==sha(run/'frozen_registry.json')
        assert manifest['campaigns_sha256']==sha(run/'campaigns.csv')
        assert registry['frozen_before_test_key_access'] is True
        campaigns=pd.read_csv(run/'campaigns.csv');expected=manifest['task_count']*manifest['campaigns_per_task']*len(POLICIES)
        assert len(campaigns)==expected and not campaigns.duplicated(['task_id','policy','campaign']).any()
        assert set(campaigns.policy)==set(POLICIES)
        counts['campaign_rows']+=len(campaigns)
        cfg=json.loads((run/'config.json').read_text())['config']
        for item in registry['models']:
            task=item['task_id'];bank=ROOT/'data/banks'/f'{task}.npz';model=run/'models'/f'{task}.npz'
            assert sha(bank)==item['bank_sha256'];counts['banks_sha256_checks']+=1
            assert sha(model)==item['model_sha256']
            with zipfile.ZipFile(model) as z:assert z.testzip() is None
            counts['models']+=1;counts['npz_crc_checks']+=1
        for item in manifest['episode_archives']:
            task=item['task_id'];path=run/'episodes'/f'{task}.npz';assert sha(path)==item['sha256']
            with zipfile.ZipFile(path) as z:assert z.testzip() is None
            counts['episodes']+=1;counts['npz_crc_checks']+=1
            with np.load(path) as z,np.load(ROOT/'data/banks'/f'{task}.npz') as bank:
                actual=z['T'];chart=z['chart'];scenario=z['scenario'];rep=z['replicate'];q=z['query'];sw=z['switch']
                expected_T=bank['test_T'][scenario[None,:,:],chart,rep[None,:,:]]
                assert np.array_equal(actual,expected_T),'Selected chart/replay length mismatch'
                assert not q[:,:,-1].any();assert np.all(q.sum(axis=-1)<=cfg['budget'])
                meta=json.loads((ROOT/'data/banks'/f'{task}.json').read_text());H=meta['H']
                assert np.asarray(meta['certified'])[chart].all()
                calc=np.minimum(actual,H).sum(axis=-1)/H+q.sum(axis=-1)*cfg['review_cost']+sw.sum(axis=-1)*cfg['switch_cost']
                for ip,policy in enumerate(POLICIES):
                    rows=campaigns[(campaigns.task_id==task)&(campaigns.policy==policy)].sort_values('campaign')
                    assert np.allclose(calc[ip],rows.cost.to_numpy(),rtol=0,atol=1e-11)
                    assert np.array_equal(q[ip].sum(axis=-1),rows.reviews.to_numpy())
                    assert np.array_equal(sw[ip].sum(axis=-1),rows.switches.to_numpy())
                counts['policy_episodes']+=actual.size
        details.append({'run':str(run.relative_to(ROOT)),'tasks':manifest['task_count'],'campaign_rows':len(campaigns),'status':'passed'})
    result={'status':'passed','protocol_sha256':ph,'protocol_pinned_code_matches':code,'counts':counts,'runs':details,
            'scientific_outputs_recomputed':False,'presentation_only_enrichment':'enhance_cases.py reconstructs the exact filter along the two prespecified saved traces; numerical replay and original protocol files are unchanged.',
            'scope':'Verifies retained model and episode NPZ CRCs/hashes, frozen source/bank hashes, campaign counts, replay indexing, costs, budgets, final-query prohibition and certified action masks.'}
    (ROOT/'audit/rl_integrity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
