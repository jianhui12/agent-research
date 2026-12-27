from dav.source_eval import arm
from dav.source_policy import View
from dav import source120 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_120():
    r=sample()
    a=arm(r,'v120')
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["accepted"]==[0]
    r["table"][6][1].update(value=7,raw='{"product":7,"result":7}')
    assert arm(r,"v119")["accepted"]==[0]
    b=arm(r,"v120")
    assert b["rejected"]==[0] and b["accepted"]==[]
    assert b["w"]==10 and b["final"][:4]==[6]*4
