from dav.wide_eval import evaluate
from dav.wide_engine import rule,run,index
from dav import wide124 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))['sample']


def test_policy_124():
    t,r=sample()
    name='v124'
    a=evaluate(t,r,['initial','leaf',name,'all_'+name])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    assert rule('all_'+name).review is rule(name).review
    z=evaluate(t,r,["initial","leaf","v123",name])["arms"]
    assert z["v123"]["final"]==z[name]["final"]
    assert z["v123"]["w"]>z[name]["w"] and z[name]["w"]==t["n"]
