"""把审批后发生的新偏好与原始商品更正分开验证。"""
import pytest

from dav import revise_world as rw
from dav.revise_live import MovingWorld


def buyer(monkeypatch, pending=0, budget=9, rate=1.):
    monkeypatch.setattr(rw, "prior", lambda model, band: tuple(
        int(i == 2*pending) for i in range(8)))

    def responses(model, action, k, mute):
        if action == "A":
            return {"yes": 1.}
        if action == "P":
            return {"change" if k else "same": 1.}
        return {"unsure": 1.}

    monkeypatch.setattr(rw, "kernel", responses)
    return MovingWorld(8, 137, "base", 0, budget, rate)


def test_two_new_requirements_then_new_approval_and_receipt(monkeypatch):
    w = buyer(monkeypatch, budget=5)
    original = w.view()["values"]
    assert len(original) == 7 and original[-1] == 0
    assert w._goal == original
    for count in (1, 2):
        assert w.step("A") == "amend"
        v = w.view()
        assert v["values"] == original[:6]+(count,) == w._goal
        assert v["version"] == count and v["left"] == 5-count
        assert not v["ticket"] and not v["written"]
        assert w._version == 0
    assert w.step("A") == "yes"
    v = w.view()
    assert w._ticket == (2, 2, v["values"])
    assert w.step("W") == "written" and w.step("R") == "receipt"
    assert w._order == v["values"]
    m = w.metrics()
    assert m["steps"] == 5 and m["offers"] == m["approvals"] == 3
    assert m["amendments"] == 2
    assert m["success"] == m["amended"] == m["double"] == 1
    assert m["amended_ok"] == m["double_ok"] == 1
    assert not any(m[k] for k in ("early", "wrong", "stale", "blocked",
                                  "after_yes", "yes_revised", "initial", "changes"))


def test_no_write_with_cancelled_permission(monkeypatch):
    w = buyer(monkeypatch)
    assert w.step("A") == "amend"
    assert w.step("W") == "blocked"
    m = w.metrics()
    assert m["blocked"] == m["amended"] == m["approvals"] == 1
    assert not any(m[k] for k in ("writes", "success", "amended_ok", "double", "stale"))


def test_external_changes_do_not_consume_original_queue(monkeypatch):
    w = buyer(monkeypatch, pending=2)
    goal = w._goal[:6]
    for i, action in enumerate("APAP", 1):
        assert w.step(action) == ("amend" if action == "A" else "change")
        v = w.view()
        assert v["version"] == i and w._version == i//2
        assert v["values"][-1] == (i+1)//2
        assert w._goal[:6] == goal and not v["ticket"]
    assert w.view()["values"] == w._goal
    assert [w.step(a) for a in "AWR"] == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["changes"] == m["initial"] == m["amendments"] == 2
    assert m["after_yes"] == m["early"] == m["double_ok"] == 1
    assert m["success"] == 1 and m["wrong"] == 0


def test_reapproval_cannot_fix_unrevealed_item_by_itself(monkeypatch):
    w = buyer(monkeypatch, pending=1)
    assert [w.step(a) for a in "AAAWR"] == ["amend", "amend", "yes", "written", "receipt"]
    m = w.metrics()
    assert m["wrong"] == m["writes"] == m["receipt"] == m["early"] == 1
    assert not any(m[k] for k in ("double_ok", "success", "changes", "stale"))


def test_last_budget_step_cannot_grant_extra_time(monkeypatch):
    w = buyer(monkeypatch, budget=1)
    assert w.step("A") == "amend"
    assert w.view()["done"] and not w.view()["ticket"]
    assert w.step("A") == "blocked"
    assert w.metrics()["amendments"] == w.metrics()["steps"] == 1
    assert not w.metrics()["writes"]


@pytest.mark.parametrize("invalidate", ["version", "delivery", "review"])
def test_reissued_ticket_still_checks_the_public_version_and_delivery(monkeypatch, invalidate):
    w = buyer(monkeypatch)
    assert [w.step("A") for _ in range(3)] == ["amend", "amend", "yes"]
    if invalidate == "version":
        w._ticket = (w._left, w._version, w._values)
    elif invalidate == "delivery":
        w._values = w._values[:6]+(0,)
    else:
        assert w.step("V") == "unsure"
    assert w.step("W") == "blocked" and not w.metrics()["writes"]


def test_zero_rate_preserves_base_world():
    for i in range(48):
        args = (i, 137, "base", i % 2, 7)
        base, live = rw.World(*args), MovingWorld(*args, rate=0.)
        for action in "PVAPAWR":
            before, extended = base.view(), live.view()
            assert extended == dict(before, values=before["values"]+(0,))
            if before["done"]:
                break
            assert base.step(action) == live.step(action)
        m = live.metrics()
        assert all(m[k] == v for k, v in base.metrics().items())
        assert not any(m[k] for k in ("amendments", "amended", "double", "amended_ok", "double_ok"))


def test_feedback_draw_uses_approval_number_not_total_steps(monkeypatch):
    buyer(monkeypatch)
    for i in range(32):
        a, b = (MovingWorld(i, 137, "base", 0, 9, .45) for _ in range(2))
        for _ in range(3):
            assert b.step("V") == "unsure"
            assert a.step("A") == b.step("A")
            assert a.step("P") == "same"


@pytest.mark.parametrize("rate", [-.01, 1.01, float("nan")])
def test_invalid_rate(rate):
    with pytest.raises(ValueError):
        MovingWorld(0, 137, "base", 0, 5, rate)
