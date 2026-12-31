import pytest
from dav.relay_gate import successors
from dav.relay_run import run_one, FIELDS


def test_reserve():
    q=.075
    for r in (0., .0057, 1.):
        a,b=successors(.01,q,.0045,384,r)
        assert b <= .01 <= a
        assert a*(1-q)+b*q==pytest.approx(.01)
        assert b>=min(.01,r)


@pytest.mark.parametrize("a", ["save","wait","bridge","short","wide","lean","target"])
def test_budget(a):
    r=dict(zip(FIELDS,run_one(("cluster",343,12288,300,a))))
    assert r["channel"] == 0
    assert r["used"] <= 300 and not r["stale"]
    assert r["starts"] <= r["epochs"]
