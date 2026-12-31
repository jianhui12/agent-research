import pytest

from dav.panel_run import job
from dav.panel_trial import MAIN, ARMS, SECOND, N, REPS, settings


@pytest.mark.parametrize("arm", sorted(set(ARMS+SECOND)))
def test_closed_loop(arm):
    for name in ("queues", "switch", "tainted"):
        r = job((name, 661, 512, 12, 8, arm))[3]
        assert not r["blocked"] and not r["stale"] and r["used"] <= 8
        assert r["success"]+r["wrong"] == sum(r["size"+str(g)] for g in range(3))
        if arm not in ("late", "raw"):
            assert not r["debt"]
        if arm in ("static", "flat"):
            assert r.get("htloss", 0.) == r.get("htprior", 0.)


def test_separation():
    a, b, c = [settings(k)[2] for k in ("main", "transfer", "quota")]
    assert a+len(MAIN)*100 < b and b+400 < c and REPS < 100 and N//64 == 384
    with pytest.raises(ValueError):
        settings("test")
