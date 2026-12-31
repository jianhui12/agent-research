from math import exp, expm1
import pytest
from dav.panel_risk import LAM
from dav.renew_tight import Tight
from dav.renew_run import run_one


def test_updated():
    for p in (0., .001, .05, .9, 1.):
        z = Tight(384).quote(p, .2)
        assert exp(LAM*(1-z.b))*(1+z.p*expm1(-LAM*z.c)) <= 1+1e-10


@pytest.mark.parametrize("arm", ["tight", "gate", "trim"])
def test_checks(arm):
    r = run_one(("recovery", 7777, 11500, 180, arm))
    assert r["used"] <= (135 if arm == "trim" else 180)
    assert r["writes"] == r["success"]+r["wrong"]
    if arm == "gate":
        assert r["probes"] > 0
