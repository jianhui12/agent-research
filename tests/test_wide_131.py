from dav.wide_eval import evaluate
from dav.wide_engine import rule,run,index
from dav import wide131 as policy
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))['sample']


def test_policy_131():
    from dav.wide_extra import extend
    fixed=runpy.run_path(str(Path(__file__).with_name('test_wide_bank.py')))['Fixed']
    t,r=sample()
    r['table'].extend(extend(t,r,fixed())['table'])
    name='v131'
    a=evaluate(t,r,['initial','leaf',name,'all_'+name])['arms']
    assert a[name]['w']<=t['budgets'][1] and a[name]['q']<=t['budgets'][0]
    assert rule('all_'+name).review is rule(name).review
    t={"parent":[None,0,0],"leaves":[1,2],"spec":[[],[None,2,5],[None,1,7]]}
    assert policy.quiet_group(t,[10,25,17],1,10)
    assert not policy.quiet_group(t,[10,25,18],1,10)
    t["leaves"]=[1]
    assert not policy.quiet_group(t,[10,25,17],1,10)
    assert rule("all_"+name).full
