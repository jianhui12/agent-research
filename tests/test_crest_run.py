import pytest
from math import exp
from dav.crest_run import run,world,gate_value,ARMS,ADDED,FIELDS


@pytest.mark.parametrize("d",[0,30,170,600,680])
def test_gate(d):
    x=max(0,.1-.00016*d)
    assert abs(x*exp(gate_value(0,d,1))+(1-x)*exp(gate_value(0,d,0))-1)<1e-8


@pytest.mark.parametrize("arm",ARMS)
def test_closed(arm):
    vals=run(("stable",680500,3072,144,arm,5))
    assert vals==run(("stable",680500,3072,144,arm,5))
    r=dict(zip(FIELDS+ADDED,vals,strict=True))
    assert r["success"]+r["wrong"]==r["writes"]
    assert r["used"]+r["waste"]==576
    assert not r["blocked"] and not r["stale"]
    if arm=="split": assert r["pair"]==0
    if arm=="offline": assert r["audit_alarm"]==0


def test_matched():
    a,b,c=[world(x,88321,24576) for x in ("late","return","corrupt")]
    assert a[:2]==b[:2]==c[:2]
    assert any(x>.1 for x in a[1]) and a[1][0]==0
    assert not any(b[2].pair(t,1)[0] for t in range(512))
    with pytest.raises(ValueError): world("unknown",1,4000)
