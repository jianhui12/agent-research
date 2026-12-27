from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_110():
    r=row()
    a=arm(r,'v110',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["calls"]==0
    t=[[(0,7,{"a":8},8)] for _ in range(4)]
    assert arm(r,"v110",t)["saved"]==1
    assert not arm(r,"v110",[[(0,77,{"a":88},88)]])["calls"]
