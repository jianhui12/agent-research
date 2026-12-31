from dav.tide_run import run_one,FIELDS,schedule
from dav.tide_final import ARMS,MAIN,STRESS
import pytest


@pytest.mark.parametrize("arm",ARMS)
def test_controls(arm):
    x=dict(zip(FIELDS,run_one(("archive",9367,8192,360,arm,"dialog"))))
    controls=x["used"]+3*x["pairs"]-4*(x["anchors"]+x["fresh"]+x["old"]+x["probes"])
    assert 0<=controls<=x["probes"]
    if arm in ("mix","discount","once"):
        assert 0<controls<x["probes"]
    if arm=="once": assert not x["pairs"]
    if arm=="serial": assert not controls


def test_domains():
    assert not set(MAIN).intersection(STRESS)
    assert all(len(schedule("shift",seed,24576)[1])==24576 for seed in range(40))
