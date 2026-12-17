"""Functional adapter demonstration using explicitly fabricated observations."""
from __future__ import annotations
import json,tempfile
from pathlib import Path
from feedback_adapter import FeedbackSession

ROOT=Path(__file__).resolve().parents[1]


def main():
    # This first fabricated run length gives an informative-policy branch for
    # the prespecified multinomial example. It is not a human-subject outcome.
    model=ROOT/'results/rl_primary/models/multinomial_multivariate_000.npz'
    events=[]
    with tempfile.TemporaryDirectory(prefix='feedback_adapter_') as d:
        state=Path(d)/'state.json';obj=FeedbackSession.create(state,model)
        choice=obj.choose();events.append({'action':'choose','result':choice})
        result=obj.record_run(choice['episode_id'],choice['chart_id'],45)
        events.append({'action':'record_fabricated_run_length_45','result':result})
        if not result['review_requested']:raise AssertionError('Demonstration branch did not request review')
        # The waiting state must survive a save/reload.
        obj=FeedbackSession.load(state)
        for action,fn in [('blocked_next_choice',lambda:obj.choose()),
                          ('rejected_wrong_id',lambda:obj.respond('wrong:000','overdispersion'))]:
            try:fn()
            except ValueError as e:events.append({'action':action,'passed':True,'message':str(e)})
            else:raise AssertionError(action)
        result=obj.respond(choice['episode_id'],'overdispersion')
        events.append({'action':'submit_manually_specified_example_answer','answer':'overdispersion','result':result})
        try:obj.respond(choice['episode_id'],'overdispersion')
        except ValueError as e:events.append({'action':'rejected_duplicate_answer','passed':True,'message':str(e)})
        else:raise AssertionError('duplicate answer accepted')
        events.append({'action':'next_choice','result':obj.choose()})
        # An independent state tests explicit missing response at same request.
        state2=Path(d)/'missing.json';other=FeedbackSession.create(state2,model);ch=other.choose()
        req=other.record_run(ch['episode_id'],ch['chart_id'],45)
        auto=other.state['pending']['automatic_posterior'];reply=other.respond(ch['episode_id'],None)
        assert abs(other.state['history'][0]['posterior']-auto)<1e-12
        events.append({'action':'explicit_missing_answer','result':reply,'posterior_equals_automatic':True})
        report={'evidence':'Fabricated run length45 and manually specified example label; no actual practitioner or field outcome.',
                'status':'passed','events':events,'completed_first_episode':obj.state['history'][0]}
    (ROOT/'audit/feedback_demo.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
