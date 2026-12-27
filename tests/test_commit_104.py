from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_104():
    r=row()
    a=arm(r,'v104',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["calls"]==6 and a["saved"]==1
    r["panel"]["D4"]["requests"]["b"]["value"]=9
    assert arm(r,"v104",[])["writes"]==2
