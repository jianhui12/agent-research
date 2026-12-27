from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_107():
    r=row()
    a=arm(r,'v107',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert not a["writes"] and a["calls"]==6
    t=[[(0,7,{"a":8,"b":8},8)] for _ in range(5)]
    assert arm(r,"v107",t)["writes"]==3
