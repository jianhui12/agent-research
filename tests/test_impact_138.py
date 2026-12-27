from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact138 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_138():
    t,r=sample()
    name='v138'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    a=replace(z,choices=2,count=2,loss=2,future_cost=2.)
    assert policy.previous(a) and not policy.probe(a)
    assert policy.probe(replace(a,future_cost=0.))
    assert policy.probe(replace(a,alarm=True))
    assert policy.probe(replace(a,count=4))
    assert not policy.probe(replace(a,choices=1))
