from dav.impact_eval import evaluate
from dav.impact_engine import context,run,index,Node
from dataclasses import replace
from dav import impact139 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_impact_eval.py')))['sample']


def test_policy_139():
    t,r=sample()
    name='v139'
    a=evaluate(t,r,['initial','leaf',name,'full'])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    z=Node(1,False,False,1,1,4,1,1,0,1.,1.,0,1)
    from dav.impact_engine import band_check
    rows=[(1,"E","open","red","ALFA"),(2,"E","open","gold","ZULU")]
    a=band_check(replace(z,choices=2,cost=5.),rows,1)
    assert a.better and not policy.previous(a) and policy.probe(a)
    assert not band_check(z,rows,2).better
    assert band_check(z,rows+[(3,"E","held","gold","A")],2).peers==1
    t,r=sample(3)
    b=evaluate(t,r,["initial","leaf","v139","full"])["arms"]
    assert b["v139"]["tools"]>0
