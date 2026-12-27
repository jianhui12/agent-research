from dav.wide_eval import evaluate
from dav.wide_engine import rule,run,index
from dav import wide128 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))['sample']


def test_policy_128():
    t,r=sample()
    name='v128'
    a=evaluate(t,r,['initial','leaf',name,'all_'+name])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    assert rule('all_'+name).review is rule(name).review
    assert not policy.previous.probe(0,10,34,2,5,False)
    assert policy.probe(0,10,34,2,5,False)
    assert not policy.probe(1,10,115,2,5,False)
    assert policy.probe(0,10,None,1,9,False)
