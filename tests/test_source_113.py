from dav.source_eval import arm
from dav.source_policy import View
from dav import source113 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_113():
    r=sample()
    a=arm(r,'v113')
    assert 0<=a['q']<=5 and a['w']<=10
    for j in (4,5,6):
        r["table"][j][0]["value"]=6
    assert arm(r,"v113")["accepted"]==[0]
    assert arm(r,"v112")["accepted"]==[]
    assert arm(r,"v113")["final"]==arm(r,"root7")["final"]
