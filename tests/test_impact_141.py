from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact141 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_141():
    t,r=sample()
    name='v141'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    a=replace(z,count=2,loss=2,choices=2,peers=2,future_cost=2.)
    assert not policy.previous(a) and policy.probe(a)
    assert not policy.probe(replace(a,cost=2.))
    assert not policy.probe(replace(a,count=1))
    assert not policy.probe(replace(a,peers=1))
    assert policy.probe(replace(a,peers=1,better=True))
    t,r=sample(3)
    b=evaluate(t,r,["initial","leaf","v141","full"])["arms"]["v141"]
    assert all(t["leaves"][h] in b["examined"] for h in b["merged"])
