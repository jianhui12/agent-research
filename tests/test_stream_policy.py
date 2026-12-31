import pytest

from dav.stream_dev import run, transact
from dav.stream_policy import Rule, Service
from dav.stream_world import Law, StreamWorld


def scripted(coins, rate=0., budget=10, **kw):
    agent = Service(Rule(**kw), iter(coins).__next__)
    w = StreamWorld(1, 371, Law((1., 0., 0., 0.), (0.,)*4, (0.,), quit=0., rate=rate), budget)
    w._draw = lambda c, n: (.9, .1)
    m = transact(agent, w)
    return agent, m


def test_audit_never_inherits_permit_at_last_chance():
    a, m = scripted([.9, 0.], budget=4)
    assert m["offers"] == 1 and m["writes"] == 0 and a.guard.audit == 1
    a, m = scripted([.9, 0., .99], budget=6)
    assert m["success"] and m["offers"] == 2 and a.guard.writes == 1
    assert a.guard.audit == a.renewals == a.recovered == 1


def test_two_amendments_force_three_distinct_approvals():
    a, m = scripted([.9, .99], rate=1.)
    assert m["double_ok"] == 1 and a.renewals == 2 and m["steps"] == 6
    _, m = scripted([.9], rate=1., renew=False)
    assert not m["writes"] and not m["stale"]


def test_stamp_blocks_swapped_offer():
    a = Service(Rule(), lambda: .99)
    a.begin()
    v = dict(left=5, ticket=False, values=(1,), version=1, written=False, done=False)
    a.observe(v, "A", "yes")
    assert a.action(dict(v, left=4, ticket=True, values=(2,))) == "S"


def test_control_does_not_clear_the_current_proposal():
    a = Service(Rule(), lambda: 0.)
    a.begin()
    a.observe({}, "V", "change")
    assert a.action(dict(ticket=False, written=False, done=False, left=6)) == "C"
    a.observe({}, "C", "fixed")
    assert a.clears == 0 and a.changes == 1 and a.alarms[2].n == 1


@pytest.mark.parametrize("rule", (Rule(), Rule(adapt=True, pressure=True),
                                  Rule(robust=True), Rule(guarded=False)))
def test_reproducible_and_complete(rule):
    t = run(rule, "joint", 821, 128)
    assert t == run(rule, "joint", 821, 128)
    assert t["receipt"] == t["writes"] and t["blocked"] == t["stale"] == 0
    assert t["steps"] <= 12*t["size"] and sum(t["trials"]) <= t["controls"]
