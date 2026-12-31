from copy import copy
import pytest

import dav.relay_world as env
from dav.panel_agent import Agent
from dav.renew_run import session, Window


def scripted(monkeypatch, *, swapped=False, first=False, package=False, missed=False,
             amend=False, delay=False, unresolved=False, budget=12):
    """指定一条动作随机带，保持客户、审批、复核三个区段互不重叠。"""
    raw = bytearray([255])*(16+11*budget)
    if first:
        raw[14] = 0
    if package:
        raw[17] = 0
    if not missed:
        for i in range(budget):
            raw[18+3*i] = 0
    if amend:
        start = 16+3*budget
        raw[start+3] = raw[start+5] = 0
    if delay:
        raw[16+5*budget+5] = 30
    if unresolved:
        raw[16+5*budget+1] = 0

    class Tape:
        def digest(self, n):
            assert n == len(raw)
            return bytes(raw)
    monkeypatch.setattr(env, "shake_128", lambda tag: Tape())
    return env.RelayWorld(27, 648, float(swapped), budget)


def play(world, actions):
    return [world.step(a) for a in actions]


def test_revision_coupled_items_and_reauthorization(monkeypatch):
    w = scripted(monkeypatch, first=True, package=True, amend=True, delay=True)
    assert set(w.view()) == {"ticket", "version", "values", "left", "written", "done"}
    with pytest.raises(RuntimeError):
        w.metrics()
    initial = w.view()["values"]
    assert w.step("T") == "change"
    once = w.view()["values"]
    assert [i for i in range(7) if initial[i] != once[i]] == [1]
    assert w.step("T") == "change"
    twice = w.view()["values"]
    assert [i for i in range(7) if once[i] != twice[i]] == [2, 5]
    assert twice[2] == twice[5]
    assert play(w, "APL") == ["yes", "??", "00"]
    assert not w.view()["ticket"]
    assert play(w, "AA") == ["amend", "amend"]
    assert not w.view()["ticket"] and w.view()["version"] == 4
    assert w.view()["values"] == twice[:6]+(2,)
    assert play(w, "AWR") == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["double_ok"] == m["fresh"] == m["waits"] == m["success"] == 1
    assert m["changes"] == m["approvals"] == 2 and not m["stale"]


def test_hidden_swap_with_unanimous_approval(monkeypatch):
    w = scripted(monkeypatch, swapped=True)
    assert play(w, "TTAP") == ["clear", "clear", "yes", "00"]
    assert play(w, "AWR") == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["writes"] == m["wrong"] == m["wrong_old"] == m["both_clear_bad"] == 1
    assert not m["wrong_new"] and not m["success"]


def test_unexpressed_new_requirement(monkeypatch):
    w = scripted(monkeypatch, package=True, missed=True)
    assert play(w, "TAWR") == ["clear", "yes", "written", "receipt"]
    m = w.metrics()
    assert not m["wrong_old"] and m["wrong_new"] and m["wrong"]


@pytest.mark.parametrize("fault", (False, True))
def test_copied_commit_and_real_session(monkeypatch, fault):
    w = scripted(monkeypatch, swapped=fault)
    assert play(w, "APA") == ["yes", "00", "yes"]
    seen = w.view()
    shadow = copy(w)
    assert play(shadow, "WR") == ["written", "receipt"]
    assert shadow.metrics()["wrong"] == int(fault)
    assert w.view() == seen and not w.view()["written"]
    assert w.step("S") == "stop" and not w.metrics()["writes"]
    for probe in (False, True):
        control = Agent("cautious", 1000, 30)
        control.ledger = Window(30)
        control.ledger.cash = 150.
        score, answer = session(scripted(monkeypatch, swapped=fault), control, 1, 12, probe)
        assert score["writes"] == int(not probe)
        assert score["wrong"] == int(not probe and fault)
        assert answer == (int(fault) if probe else None)


def test_seeded_coupling_without_fixtures():
    for i in range(96):
        base, corrupt = (env.RelayWorld(i, 907, f, 12) for f in (0., 1.))
        assert base._target == corrupt._target
        for op in "TTAPAWR":
            a, b = base.view(), corrupt.view()
            x, y = a.pop("values"), b.pop("values")
            assert a == b and x[0] != x[3]
            assert y == (x[3],)+x[1:3]+(x[0],)+x[4:]
            if a["done"]:
                break
            if op in "PW" and not a["ticket"]:
                continue
            if op == "R" and not a["written"]:
                continue
            assert base.step(op) == corrupt.step(op)
        if not base.view()["done"]:
            assert base.step("S") == corrupt.step("S")
        assert base._target == corrupt._target
        assert corrupt.metrics()["wrong"] == corrupt.metrics()["writes"]


@pytest.mark.parametrize("ops", ("L", "P", "W", "ATW", "APW", "APL", "AA", "AWW"))
def test_single_use(monkeypatch, ops):
    w = scripted(monkeypatch)
    assert play(w, ops)[-1] == "blocked"
    assert w.metrics()["blocked"] and not w.view()["ticket"]


@pytest.mark.parametrize("field", ("_ver", "_route", "_draft"))
def test_ticket_binding(monkeypatch, field):
    w = scripted(monkeypatch)
    assert w.step("A") == "yes"
    setattr(w, field, (0,)*6 if field == "_draft" else 1)
    assert w.step("W") == "blocked" and not w.metrics()["writes"]


def test_wait_once_and_receipt(monkeypatch):
    w = scripted(monkeypatch, unresolved=True)
    assert play(w, "APLL") == ["yes", "?0", "?0", "blocked"]
    w = scripted(monkeypatch, budget=2)
    assert play(w, "AWR") == ["yes", "written", "blocked"]
    assert w.metrics()["writes"] and not w.metrics()["success"]


@pytest.mark.parametrize("args", ((-1, 0, 0., 12), (0, 0, -.1, 12), (1, 1, 1.1, 12),
                                  (0, 0, float("nan"), 12), (1, 1, 0., 0)))
def test_input(args):
    with pytest.raises(ValueError):
        env.RelayWorld(*args)
