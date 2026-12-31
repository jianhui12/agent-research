import pytest
from dav.relay_gate import Unlock
from dav.relay_run import run_one, FIELDS
from dav.relay_stats import compare


@pytest.mark.parametrize("arm", ("wide","matched","single","loose"))
def test_same_cost_and_history(arm):
    a = dict(zip(FIELDS, run_one(("mild",476,12288,384,arm))))
    b = dict(zip(FIELDS, run_one(("mild",476,12288,384,"wide"))))
    assert a["success"]-a["after_ok"] == b["success"]-b["after_ok"]
    assert a["used"] <= 384
    g = Unlock(arm,2,384)
    g.observe(8,1,380)
    assert g.next == 968 and not g.open


def test_invalid_null_and_last_slot():
    with pytest.raises(ValueError):
        Unlock("fixed",1,384,threshold=.005)
    t = Unlock("joint",1,384)
    t.e=1-1e-15
    assert t.need() == 1 and not t.time(0,1,8)


def test_matched():
    a = Unlock("matched",3,384)
    a.observe(8,0,380)
    assert a.e == pytest.approx(a.alpha*(.5*.9955/.925+.5))
    assert a.next == 8


def test_pairing():
    d = dict(fields=["success","writes","wrong","early"],n=100, seeds={"x":[1,2,3]},
             paired={"x/a":[[70,76,6,2]]*3,"x/b":[[82,84,2,0]]*3})
    x = compare(d,"a","b",reps=100)
    assert x["mean"]==[-12]*3 and x["any"]==[100]*3 and x["err10k"]==[400]*3
