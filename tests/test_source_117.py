from dav.source_eval import arm
from dav.source_policy import View
from dav import source117 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_117():
    r=sample()
    a=arm(r,'v117')
    assert 0<=a['q']<=5 and a['w']<=10
    v=View(r)
    v.scale=(1,)*7
    assert not rule.probe(v,0)
    v.prefix[4]=10
    assert rule.probe(v,0)
    assert not rule.probe(v,2)
    v.scale=(2,)*7
    assert rule.probe(v,2)
