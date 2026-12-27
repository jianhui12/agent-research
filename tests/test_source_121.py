from dav.source_eval import arm
from dav.source_policy import View
from dav import source121 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_121():
    r=sample()
    a=arm(r,'v121')
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["accepted"]==[0]
    r["table"][6][1].update(value=7,raw='{"product":7,"result":7}')
    assert not arm(r,"v120")["accepted"]
    assert arm(r,"v121")["accepted"]==[0]
    for i in (4,5):
        r["table"][i][1].update(value=7,raw='{"product":7,"result":7}')
    b=arm(r,"v121")
    assert b["rejected"]==[0] and b["w"]==10
    r=sample(1)
    r["table"][2][1].update(value=7,raw='{"product":7,"result":7}')
    assert arm(r,"v121")["rejected"]==[0]
