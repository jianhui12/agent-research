from dav.wide_eval import evaluate
from dav.wide_engine import rule,run,index
from dav import wide123 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))['sample']


def test_policy_123():
    t,r=sample()
    name='v123'
    a=evaluate(t,r,['initial','leaf',name,'all_'+name])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    assert rule('all_'+name).review is rule(name).review
    assert a[name]["q"]==3
    assert a[name]["final"][0]==17
    assert not policy.review((False,True,True),2,7,True)
    assert policy.review((True,False,False),1,8,False)
