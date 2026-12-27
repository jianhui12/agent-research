from dav.wide_eval import evaluate
from dav.wide_engine import rule,run,index
from dav import wide125 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))['sample']


def test_policy_125():
    t,r=sample()
    name='v125'
    a=evaluate(t,r,['initial','leaf',name,'all_'+name])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    assert rule('all_'+name).review is rule(name).review
    from dav.wide_bank import signals
    assert policy.review(signals(11691,12031,240),1,240,False)
    assert not policy.review(signals(123,182,50),1,50,True)
    assert a[name]["q"]==t["budgets"][0]
