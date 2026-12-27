from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact140 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_140():
    t,r=sample()
    name='v140'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    a=replace(z,count=4,choices=3,peers=1)
    assert policy.previous(a) and not policy.probe(a)
    assert policy.probe(replace(a,peers=2))
    assert policy.probe(replace(a,better=True))
    assert policy.probe(replace(a,alarm=True))
    assert policy.probe(replace(a,choices=0,peers=0))
    t,r=sample(3)
    b=evaluate(t,r,["initial","leaf","v140","full"])["arms"]["v140"]
    assert all(t["leaves"][h] in b["examined"] for h in b["merged"])
