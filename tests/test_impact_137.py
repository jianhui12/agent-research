from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact137 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_137():
    t,r=sample()
    name='v137'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    a=replace(z,leaf=True,choices=2,loss=2,cost=1.08)
    assert not policy.previous(a) and policy.probe(a)
    assert not policy.probe(replace(a,cost=1.15))
    assert not policy.probe(replace(a,choices=1))
    assert policy.probe(replace(z,alarm=True))
