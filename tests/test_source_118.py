from dav.source_eval import arm
from dav.source_policy import View
from dav import source118 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_118():
    r=sample()
    a=arm(r,'v118')
    assert 0<=a['q']<=5 and a['w']<=10
    from dav import source117
    v=View(r)
    v.scale=(1,)*7
    v.prefix[4]=10
    assert source117.probe(v,1) and not rule.probe(v,1)
    v.scale=(2,)*7
    assert rule.probe(v,1)
