import pytest
from dav.panel_prefix import Prefix
from dav.panel_run import job


def test_three_hits():
    d = Prefix(10, True)
    for i in range(3):
        q = d.quote(.013, .02)
        assert q.b < 1e-9 and q.c <= (d.cash-1)/3+1e-10
        assert d.post(i, q, 0)
        d.settle(i, "bad")
    assert d.cash > 1 and d.quote(.015, .01) is not None


@pytest.mark.parametrize("arm", ["both", "cautious", "buffer"])
def test_quota_and_stale(arm):
    r = job(("switch", 615, 2600, 12, 40, arm))[3]
    assert not r["debt"] and not r["stale"] and not r["blocked"] and r["used"] <= 40
    if arm != "buffer":
        assert not r["depth1"] and not r["size2"]
