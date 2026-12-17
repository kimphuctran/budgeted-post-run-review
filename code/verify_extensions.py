"""Read-only verification of supplied extension outputs and frozen identities."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
from PIL import Image
import fitz
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert sha(ROOT/'protocol.json')=='8c00e6cb1588c056a6da41b92d25c8a4eab818e00312b3cc6ade8d302ec7d975'
 e=ROOT/'results/expanded';m=json.loads((e/'manifest.json').read_text())
 assert sha(ROOT/'protocol_expanded.json')==m['protocol_sha256']
 assert sha(e/'frozen_registry.json')==m['frozen_registry_sha256']
 for p,h in m['campaign_hashes'].items():assert sha(e/p)==h,p
 for p,h in m['source_sha256'].items():assert sha(ROOT/'code'/p)==h,p
 g=ROOT/'results/gate';registry=json.loads((g/'frozen_registry.json').read_text())
 assert sha(ROOT/'protocol_gate.json')==registry['protocol_sha256']
 for v in registry['models']:
  assert sha(g/'models'/f"{v['task']}_{v['policy']}.npz")==v['sha256']
  assert sha(ROOT/'data/banks'/f"{v['task']}.npz")==v['bank_sha256']
 assess=0
 for p in g.glob('*/summary.json'):
  s=json.loads(p.read_text());r=s['range']
  for e in s['environment_records']:
   if e['phase']!='assessment':continue
   f=p.parent/f"assessment_{e['environment']}.npz"
   with np.load(f,allow_pickle=False) as z:
    a=z['costs'];q=z['reviews']
    assert hashlib.sha256(a.tobytes()).hexdigest()==e['costs_sha256'],f
    assert a.shape==(4,20000) and q.shape==a.shape
    assert np.all(q[0]==0) and np.all(q<=4)
    diff=a[1:]-a[:1]
    assert diff.min()>=r[0]-1e-10 and diff.max()<=r[1]+1e-10
    assert np.allclose(a.mean(1),e['mean_costs'],rtol=0,atol=1e-12)
   assess+=1
 assert assess==80
 zero=[];archives=0
 for folder in ['code','paper','figures','data','results']:
  for p in (ROOT/folder).rglob('*'):
   if not p.is_file() or '__pycache__' in p.parts:continue
   if p.stat().st_size==0:zero.append(str(p.relative_to(ROOT)))
   if p.suffix=='.npz':
    with zipfile.ZipFile(p) as z:assert z.testzip() is None,p
    archives+=1
 assert not zero,zero
 for p in (ROOT/'figures').glob('*.png'):
  with Image.open(p) as im:im.verify()
 for p in (ROOT/'figures').glob('*.pdf'):
  with fitz.open(p) as d:assert len(d)==1
 c=pd.read_csv(ROOT/'results/certificate_study/replicate_results.csv');assert len(c)==16500
 d=pd.read_csv(g/'summary.csv');d=d[(d.n==200000)&(d.method=='empirical_bernstein_iut')&(d.environment=='nominal')]
 assert dict(zip(d['set'],d.accepted_tasks))=={'nominal':8,'mild':5,'broad':1}
 result={'status':'passed','original_protocol_unchanged':True,'expanded_campaign_hashes':len(m['campaign_hashes']),
         'frozen_gate_models':len(registry['models']),'gate_assessment_cost_hashes':assess,
         'npz_archives_crc_checked':archives,'certificate_replicate_rows':len(c),
         'zero_byte_scientific_files':zero,'all_figure_pngs_and_pdfs_valid':True,
         'gate_acceptance':{'nominal':8,'mild':5,'broad':1}}
 print(json.dumps(result,indent=2))
 return result
if __name__=='__main__':main()
