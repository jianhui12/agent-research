from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact134 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_134():
    t,r=sample()
    name='v134'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    risky=replace(z,choices=3,loss=2)
    assert policy.probe(risky)
    assert not policy.probe(replace(risky,cost=2.))
    assert policy.probe(replace(risky,cost=20.,count=4))
