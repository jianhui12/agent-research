from dav.recur_cross import archive,certificate,denominator
import pytest


def test_counts():
    r=archive()
    assert r["totals"][0]==8650752
    assert r["primary"]==[126716,-126716]


def test_reference():
    r=certificate()
    assert 0<r["extra"]<.004<.1<r["tighter"]


def test_reject():
    with pytest.raises(AssertionError):
        denominator({"regret":[1,0,46,24,0,0,0,96,0,0]},48)
    with pytest.raises(AssertionError):
        denominator({"regret":[2,0,46,25,0,0,0,96,0,0]},48)
