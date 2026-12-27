from dav.source_eval import arm
from dav.source_policy import View
from dav import source116 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_116():
    r=sample()
    a=arm(r,'v116')
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["accepted"]==[0]
    v=View(sample(1))
    assert not rule.probe(v,0) and rule.probe(v,3)
    v.prefix[4]=20
    assert rule.probe(v,0) and rule.probe(v,1)
    branch=View(r)
    assert not rule.probe(branch,0) and rule.probe(branch,2)
