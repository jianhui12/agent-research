from math import log1p, expm1
import pytest
from dav.renew_tail import Filter, upper_tail
from dav.renew_run import run_one


def test_quantile():
    assert upper_tail(.04, 80, 0) == pytest.approx(32.)
    assert upper_tail(.2, 8, -4) == 8
    with pytest.raises(ValueError):
        upper_tail(-1, 2, 1)
    f = Filter()
    for c in (80, 160, 330, 700):
        m = f.size(90, c, .008)
        loss = lambda j: -log1p(j*expm1(-.008))/.008
        p = .018+.292*f.posterior
        assert upper_tail(p, loss(m), 0.) <= .14*c+1e-7
        assert m == 90 or upper_tail(p, loss(m+1), 0.) > .14*c


def test_unlock():
    f = Filter()
    for j in range(5):
        f.update(j, 1)
    assert f.locked
    for j in range(13):
        f.probe(100+j*60, 0)
    assert f.locked
    for j in range(13, 25):
        f.probe(100+j*60, 0)
    assert not f.locked


@pytest.mark.parametrize("arm", ["filter", "risk", "exact", "safe", "defer", "mute"])
def test_archive(arm):
    row = run_one(("cold", 1224, 2700, 45, arm))
    assert row["used"] <= 45
    assert row["writes"] == 554 if arm == "safe" else row["writes"] > 554
    if arm == "defer":
        assert row.get("old", 0) == 0
