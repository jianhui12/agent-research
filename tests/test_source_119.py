from dav.source_eval import arm
from dav.source_policy import View
from dav import source119 as rule
import runpy
from pathlib import Path

sample=runpy.run_path(str(Path(__file__).with_name('test_source_eval.py')))['sample']


def test_policy_119():
    r=sample()
    a=arm(r,'v119')
    assert 0<=a['q']<=5 and a['w']<=10
    import pytest
    from dav.source_eval import evaluate
    v=View(r)
    with pytest.raises(KeyError):
        v.product(4,6)
    for i in range(4):
        r["table"][i][0]["value"]=6
    r["table"][4][0].update(value=9000,raw='{"product":5,"result":9000}')
    arms=evaluate(r,["none","v103","v119"],"v119")["arms"]
    assert arms["v119"]["final"][4]==6
    assert arms["shadow"]["final"][4]==9000
    assert arms["shadow"]["requests"]==arms["v119"]["requests"]
    r["table"][0][0]["value"]=7
    r["table"][4][1].update(value=9000,raw='{"product":5,"result":9000}')
    assert arm(r,"v119")["final"][4]==9000
