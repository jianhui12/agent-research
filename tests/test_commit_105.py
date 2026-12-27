from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_105():
    r=row()
    a=arm(r,'v105',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["writes"]==0
    train=[[(0,7,{"a":8},8)] for _ in range(8)]
    assert arm(r,"v105",train)["writes"]==3
