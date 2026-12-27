from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_111():
    r=row()
    a=arm(r,'v111',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["calls"]==0
    train=[[(0,7,{"a":8},8),(1,7,{"a":8},7),(2,7,{"a":8},7)]]*4
    assert arm(r,"v111",train)["calls"]==1
    assert arm(r,"v111",train)["requests"]==[(0,"a")]
