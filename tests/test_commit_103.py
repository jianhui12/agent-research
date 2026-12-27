from dav.commit_eval import arm
from dav.commit_policy import View, propose
import runpy
from pathlib import Path

row = runpy.run_path(str(Path(__file__).with_name('test_commit_eval.py')))['row']


def test_policy_103():
    r=row()
    a=arm(r,'v103',[])
    assert 0<=a['q']<=5 and a['w']<=10
    assert a["calls"]==3 and a["saved"]==1
    assert arm(r,"always_a",[])["j"]==a["j"]
