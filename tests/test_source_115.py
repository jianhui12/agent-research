from dav.source_eval import arm
from dav.source_policy import View
from dav import source115 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_115():
    r=sample()
    a=arm(r,'v115')
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["q"]==0
    for j in (4,5,6):
        r["table"][j][0]["value"]=6
    for z in r["checks"].values():
        z["value"]="pass"
    b=arm(r,"v115")
    assert b["q"]==4 and not b["accepted"]
    r["checks"]["0"]["value"]="fail"
    assert arm(r,"v115")["accepted"]==[0]
