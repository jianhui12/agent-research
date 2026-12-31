from random import Random
import pytest
from dav.panel_prefix import Prefix
from dav.panel_risk import START, RATE
from dav.panel_run import job


def test_replay_every_prefix_in_reverse():
    d = Prefix(100)
    rng = Random(138)
    costs = []
    def verify():
        prefix = [0.]
        for b, c in costs:
            prefix.append(prefix[-1]+b+c)
        expect = min(x+len(costs)-i for i, x in enumerate(prefix))
        assert d.d-d.excess == pytest.approx(expect, abs=1e-8)
        assert d.cash == pytest.approx(START+RATE*len(costs)-expect, abs=1e-8)
        assert d.cash >= -1e-7
    for i in range(1050):
        q = d.quote(.06, .05)
        if not q:
            break
        selected = d.post(i, q, rng.random())
        costs.append([q.b, q.c*selected])
        verify()
        if i % 29 == 28:
            for k in sorted(d.open, reverse=True):
                label = rng.choices(["bad", "missing", "clean"], [1, 1, 80])[0]
                d.settle(k, label)
                if label == "clean":
                    costs[k][1] = 0.
                verify()
    assert d.releases > 0 and d.n > 100


@pytest.mark.parametrize("arm", ["joint", "noTrust", "prefix3", "always"])
def test_shock(arm):
    result = job(("shock", 3452, 1900, 12, 31, arm))[3]
    assert not result["debt"] and result["used"] <= 31 and result["saved"]
    if arm in ("joint", "noTrust"):
        assert result["probed"] > 0
