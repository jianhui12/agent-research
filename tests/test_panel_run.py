import pytest
from dav.panel_agent import Agent, Trust
from dav.panel_run import job, game
from dav.panel_world import World, Law


@pytest.mark.parametrize("arm", ["raw", "one", "two", "three", "strict", "adaptive", "late", "frozen"])
def test_budget_and_reconciliation(arm):
    for b in (7, 12):
        cfg = ("queues", 32200, 256, b, 4, arm)
        stats = job(cfg)[3]
        assert stats == job(cfg)[3]
        assert stats["used"] <= 4 and not stats["stale"] and not stats["blocked"]
        assert stats["steps"] <= b*256
        assert stats["success"]+stats["wrong"] == stats["writes"]
        if arm not in ("raw", "late"):
            assert not stats["debt"]


def test_trust_timestamp_and_decay():
    t, u = Trust(), Trust()
    t.observe(12, 1, .02, 1, "bad")
    u.observe(3, 1, .02, 1, "bad")
    assert t.value(44, 1) == pytest.approx(u.value(44, 1))
    assert t.value(44, 1) > t.value(10000, 1)
    assert t.value(44, 0) == .018
    with pytest.raises(ValueError):
        u.observe(2, 1, .02, 1, "bad")


def test_exact_script():
    law = Law(old=(1., 0., 0., 0.), fresh=0., false=(0., 0.), slow=(0., 0.),
              dropout=(0., 0.), quit=0., amend=1.)
    agent = Agent("one", 1000, 10)
    r = game(World(0, 1, law, 12), agent, 0, 12)
    assert r["steps"] == 8 and r["double_ok"] and r["approvals"] == 2


def test_no_anchors():
    r = job(("ordinary", 32001, 800, 12, 0, "adaptive"))[3]
    assert 0 < r["writes"] <= 159 and r["pause"] > 0
    assert not r["used"] and r["no_chance"] == r["writes"]
