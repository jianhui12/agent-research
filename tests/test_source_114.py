from dav.source_eval import arm
from dav.source_policy import View
from dav import source114 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_114():
    r=sample()
    a=arm(r,'v114')
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["accepted"]==[0]
    v=View(r)
    assert not rule.allow(v,2,v.oldx[2])
    assert rule.allow(v,2,v.oldx[2]+1)
    r["table"][0][0]["value"]=6
    r["old"][1]=8
    r["table"][1][0]["value"]=6
    assert 1 in arm(r,"v114")["rejected"]
