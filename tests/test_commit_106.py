from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_106():
    r=row()
    a=arm(r,'v106',[])
    assert 0<=a['q']<=5 and a['w']<=10
    from dav.cc106 import estimate
    p,h=estimate([(7,{"a":8},8),(3,{"a":4},5)])
    assert p==.4 and h==.2 and not a["writes"]
