from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_109():
    r=row()
    a=arm(r,'v109',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["writes"]==0
    t=[[(0,7,{"a":8},8)] for _ in range(5)]
    assert arm(r,"v109",t)["writes"]==0
    assert arm(r,"v109",[ep*3 for ep in t])["writes"]==3
