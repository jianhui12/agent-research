import pytest

from dav.stream_external import External, rates, severity
from dav.stream_policy import Rule, Service


def specimen(k, budget=16):
    for i in range(1536):
        w = External(i, 137, "ramp", budget)
        if w._initial == k:
            return w
    raise AssertionError("profile absent")


def test_schedule_and_conditional_bounds():
    assert severity("ramp", 1535) == 0
    assert severity("ramp", 3071) == .5
    assert severity("ramp", 4607) == 1
    assert severity("return", 3583) == 1 and severity("return", 3584) == 0
    assert severity("missing", 1535) == 0 and severity("missing", 1536) == 1
    for h in (False, True):
        for d in (0., .3, 1.):
            for r in range(1, 7):
                hit, miss = rates(h, d, r)
                assert hit >= .46 and 0 < miss < 1-hit
                if r == 1 or not d:
                    assert hit >= .85 and miss <= .03


def test_read_only_control_and_combined_turns():
    w = specimen(3)
    seen = []

    def draws(op, n):
        seen.append((op, n))
        return .99, 0.

    w._coins = draws
    assert w.step("V") == "change"
    v = w.view()
    assert w.step("C") == "fixed"
    assert w.view() == dict(v, left=v["left"]-1)
    assert w.step("V") == "change"
    assert seen == [("V", 1), ("C", 2), ("V", 3)]
    bad = specimen(1)
    assert bad.step("C") == "blocked"


def test_invoice_and_reauthorization():
    w = specimen(3)
    w._coins = lambda op, n: (.01 if op == "route" else .99,
                              .99 if op == "A" else 0.)
    assert [w.step(x) for x in "AAVVVAWR"] == [
        "amend", "amend", "change", "change", "change", "yes", "written", "receipt"]
    m = w.metrics()
    assert m["double_ok"] == m["after_yes"] == m["success"] == 1
    assert m["approvals"] == 3 and m["changes"] == 3 and w.view()["version"] == 5
    w = specimen(1)
    w._coins = lambda op, n: (.99, .99)
    assert [w.step(x) for x in "AWR"] == ["yes", "written", "receipt"]
    assert w.metrics()["wrong"] and not w.metrics()["success"]


@pytest.mark.parametrize("action", ["V", "P", "C"])
def test_interruption_destroys_ticket(action):
    w = specimen(1)
    w._coins = lambda op, n: (.99, 0.)
    assert [w.step(x) for x in "VA"] == ["change", "yes"]
    w.step(action)
    assert not w.view()["ticket"] and w.step("W") == "blocked"


def test_dropout_and_blinded_terminal_interface():
    for i in range(1536, 1600):
        a, b = (External(i, 137, kind, 10) for kind in ("return", "missing"))
        if a._initial:
            break
    assert a._initial and a.view() == b.view()
    assert set(a.view()) == {"values", "version", "ticket", "left", "written", "done"}
    with pytest.raises(RuntimeError):
        a.metrics()
    a._coins = b._coins = lambda op, n: (.25, 0.)
    assert a.step("V") == "change" and b.step("V") == "quit"
    assert b.metrics()["quit"] == 1


@pytest.mark.parametrize("kind", ["ramp", "return", "missing"])
def test_replay_through_policy(kind):
    def replay():
        service = Service(Rule(robust=True), lambda: .93)
        result = []
        for i in (0, 1536, 3583, 3584, 6139):
            w = External(i, 137, kind, 11)
            service.begin()
            while not w.view()["done"]:
                v = w.view()
                op = service.action(v)
                service.observe(v, op, w.step(op))
            m = w.metrics()
            assert not m["blocked"] and not m["stale"]
            assert m["success"]+m["wrong"] == m["writes"] == m["receipt"]
            result.append(m)
        return result
    assert replay() == replay()
