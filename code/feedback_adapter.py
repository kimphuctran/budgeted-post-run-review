"""Local single-writer reference interface for actual practitioner responses.

This adapter chooses charts and updates beliefs. The caller runs the frozen
detector and supplies its observed run length. There is no process-control or
network connection and no online refitting of the model or chart threshold.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from rl import load_model,choose_chart,outcome_bin,automatic_posterior,reviewed_posterior,predict,query_advantage


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FeedbackSession:
    def __init__(self,state_path,state,expected_revision):
        self.path=Path(state_path)
        self.state=state
        self.expected_revision=expected_revision
        model_path=Path(state['model_path'])
        if sha(model_path)!=state['model_sha256']:raise ValueError('Frozen model checksum changed')
        if sha(Path(__file__).with_name('rl.py'))!=state['core_sha256']:raise ValueError('RL core checksum changed')
        self.model,self.plans,self.config=load_model(model_path)
        self.meta=json.loads(str(self.model['meta_json']))

    @classmethod
    def create(cls,state_path,model_path):
        path=Path(state_path)
        if path.exists():raise FileExistsError(path)
        model,plans,cfg=load_model(model_path)
        meta=json.loads(str(model['meta_json']))
        state={'version':1,'revision':0,'created_utc':now(),'updated_utc':now(),
               'model_path':str(Path(model_path).resolve()),'model_sha256':sha(model_path),
               'core_sha256':sha(Path(__file__).with_name('rl.py')),'task_id':meta['task_id'],
               'phase':'ready','episode':1,'belief':cfg.initial_belief,'previous_chart':len(model['feasible']),
               'budget':cfg.budget,'pending':None,'history':[]}
        obj=cls(path,state,-1);obj.save();return obj

    @classmethod
    def load(cls,state_path):
        state=json.loads(Path(state_path).read_text())
        return cls(state_path,state,state['revision'])

    def save(self):
        if self.path.exists():
            current=json.loads(self.path.read_text())
            if current['revision']!=self.expected_revision:raise RuntimeError('Stale writer; reload the session')
        elif self.expected_revision!=-1:raise RuntimeError('Session state disappeared')
        self.state['revision']=self.expected_revision+1;self.state['updated_utc']=now()
        payload=json.dumps(self.state,indent=2,allow_nan=False)+'\n'
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,temp=tempfile.mkstemp(prefix='.feedback_',suffix='.json',dir=self.path.parent)
        try:
            with os.fdopen(fd,'w') as f:f.write(payload);f.flush();os.fsync(f.fileno())
            os.replace(temp,self.path)
        finally:
            if os.path.exists(temp):os.unlink(temp)
        self.expected_revision=self.state['revision']

    def choose(self):
        s=self.state
        if s['phase']!='ready':raise ValueError('Next chart is blocked until the current run/review is complete')
        n=self.config.horizon-s['episode']+1
        c=int(choose_chart(self.model,self.plans['selective'],n,s['budget'],s['previous_chart'],s['belief'])[0])
        pending={'episode_id':f"{s['task_id']}:{s['episode']:03d}",'episode':s['episode'],
                 'chart_id':c,'chart_name':self.meta['chart_names'][c],
                 'belief_before':s['belief'],'budget_before':s['budget'],'chosen_utc':now()}
        s['pending']=pending;s['phase']='awaiting_run';self.save();return pending.copy()

    def _check_id(self,episode_id):
        if self.state['pending'] is None or episode_id!=self.state['pending']['episode_id']:
            raise ValueError('Wrong or already completed episode ID')

    def _advance(self,posterior):
        s=self.state;p=s['pending']
        p['posterior']=float(posterior);p['next_belief']=float(predict(posterior,self.config.stay));p['completed_utc']=now()
        p['budget_after']=s['budget'];s['belief']=p['next_belief'];s['previous_chart']=p['chart_id']
        s['history'].append(p);s['pending']=None;s['episode']+=1
        s['phase']='complete' if s['episode']>self.config.horizon else 'ready'
        if s['phase']=='complete':s['completed_utc']=now()

    def record_run(self,episode_id,chart_id,run_length):
        s=self.state
        if s['phase']!='awaiting_run':raise ValueError('No run is awaiting a result')
        self._check_id(episode_id);p=s['pending']
        if chart_id!=p['chart_id']:raise ValueError('Run result does not match the selected chart')
        if isinstance(run_length,bool) or not isinstance(run_length,(int,np.integer)) or not 1<=run_length<=int(self.model['H'])+1:
            raise ValueError('Run length must be an integer in1..H+1; H+1 means censored')
        c=p['chart_id'];b=s['belief'];o=int(outcome_bin(run_length,int(self.model['H'])))
        auto=float(automatic_posterior(self.model,b,c,o));n=self.config.horizon-s['episode']+1
        advantage=float(query_advantage(self.model,self.plans['selective'],self.config,n,s['budget'],c,o,b)[0])
        request=bool(advantage>0)
        p.update(run_length=int(run_length),outcome_bin=o,automatic_posterior=auto,
                 query_advantage=advantage if np.isfinite(advantage) else None,
                 review_requested=request,run_recorded_utc=now())
        if request:
            s['budget']-=1;s['phase']='awaiting_review';p['review_requested_utc']=now();p['review_charge']=self.config.review_cost
            result={'review_requested':True,'episode_id':episode_id,'allowed_answers':self.meta['scenarios'],
                    'missing_answer_allowed':True,'budget_remaining':s['budget'],'automatic_posterior':auto,'query_advantage':advantage}
        else:
            self._advance(auto);result={'review_requested':False,'phase':s['phase'],'belief':s['belief']}
        self.save();return result

    def respond(self,episode_id,answer):
        s=self.state
        if s['phase']!='awaiting_review':raise ValueError('No requested review is awaiting an answer')
        self._check_id(episode_id);p=s['pending']
        if answer is None:y=len(self.meta['scenarios'])
        elif answer in self.meta['scenarios']:y=self.meta['scenarios'].index(answer)
        else:raise ValueError('Answer must be an allowed scenario label or explicit missing response')
        post=float(reviewed_posterior(self.model,p['belief_before'],p['chart_id'],p['outcome_bin'],y))
        p['answer']=answer;p['response_received_utc']=now();self._advance(post);self.save()
        return {'phase':s['phase'],'belief':s['belief'],'budget_remaining':s['budget']}


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('init');p.add_argument('--state',required=True);p.add_argument('--model',required=True)
    for name in ['choose','status']:
        p=sub.add_parser(name);p.add_argument('--state',required=True)
    p=sub.add_parser('record');p.add_argument('--state',required=True);p.add_argument('--episode-id',required=True);p.add_argument('--chart-id',required=True,type=int);p.add_argument('--run-length',required=True,type=int)
    p=sub.add_parser('respond');p.add_argument('--state',required=True);p.add_argument('--episode-id',required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--answer');g.add_argument('--missing',action='store_true')
    a=ap.parse_args()
    if a.command=='init':obj=FeedbackSession.create(a.state,a.model);result=obj.state
    else:
        obj=FeedbackSession.load(a.state)
        if a.command=='choose':result=obj.choose()
        elif a.command=='record':result=obj.record_run(a.episode_id,a.chart_id,a.run_length)
        elif a.command=='respond':result=obj.respond(a.episode_id,None if a.missing else a.answer)
        else:result=obj.state
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
