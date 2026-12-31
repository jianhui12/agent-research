"""中文语句绑定、隔离探测与动态许可不变量。"""
from copy import copy
import pytest

from dav import tide_dialog as dlg
from dav.panel_agent import Agent
from dav.renew_run import Window, session


@pytest.mark.parametrize("text", [
    "甲选银杏款，乙要雾松款大号，统一装礼袋。",
    "乙要雾松款大号、甲选银杏款中号，两件都用礼袋。",
])
def test_binding_not_mention_order(text):
    assert dlg.parse_order(text) == (0, 1, 3, 3, 2, 3)


@pytest.mark.parametrize("text", [
    "甲选青竹款，甲要银杏款，统一装礼袋。",
    "甲选青竹款，乙要银杏款，统一装个礼袋。",
    "甲选青竹款，乙要银杏款，统一装礼袋。别急着下单。",
])
def test_reject_extra_clauses(text):
    assert dlg.parse_order(text) is None


def test_binding_edit_and_consent():
    assert dlg.parse_edit("甲照旧，只把乙改成加大号。") == ((4,), 3)
    assert dlg.parse_edit("甲换成小号，乙不变。") == ((1,), 0)
    assert dlg.parse_edit("乙换成中号，乙不变。") is None
    assert dlg.parse_edit("临时改一下，两个都装纸盒。") == ((2, 5), 0)
    assert dlg.parse_consent("同意第3版。", 3) == ("yes", None)
    assert dlg.parse_consent("同意第3版。", 4) == ("quit", None)
    assert dlg.parse_consent("就刚才那样办吧。", 3) == ("quit", None)
    assert dlg.parse_consent("改送北门，再问我一次。", 1) == ("amend", 1)


def case(monkeypatch, *, fault=0, omit=False, repeat=False, new=False,
         route=False, ambiguous=False, budget=12):
    tape = bytearray([255])*(20+13*budget)
    if omit:
        tape[15:17] = bytes(2)
    if repeat:
        tape[17] = 0
    if new:
        tape[21] = 0
    for i in range(budget):
        tape[22+4*i] = 0
        tape[23+4*i] = i % 2
    first_ask = 20+4*budget
    if route:
        tape[first_ask+4] = tape[first_ask+7] = 0
    if ambiguous:
        tape[first_ask+2] = 0

    class Fixed:
        def digest(self, n):
            assert n == len(tape)
            return bytes(tape)
    monkeypatch.setattr(dlg, "shake_128", lambda _: Fixed())
    return dlg.DialogWorld(7, 300, fault, budget)


def play(env, actions):
    return [env.step(a) for a in actions]


def test_incremental_language_and_route(monkeypatch):
    env = case(monkeypatch, omit=True, new=True, route=True)
    with pytest.raises(RuntimeError):
        env.metrics()
    assert env.view()["values"] == (3, 1, 3, 1, 1, 3, 0)
    assert env.step("T") == "change"
    assert env.last_text == "乙照旧，只把甲改成加大号。"
    assert env.step("T") == "change" and env.last_text == "乙换成加大号，甲不变。"
    assert env.step("T") == "change" and env.last_text == "临时改一下，两个都装纸盒。"
    assert env.view()["values"] == (3, 3, 0, 1, 3, 0, 0)
    assert play(env, "APAA") == ["yes", "00", "amend", "amend"]
    assert not env.view()["ticket"] and env.view()["version"] == 5
    assert env.step("A") == "yes" and env.last_text == "同意第5版。"
    assert play(env, "WR") == ["written", "receipt"]
    out = env.metrics()
    assert out["utterances"] == 8 and not out["parse_miss"]
    assert out["fresh"] == out["double_ok"] == out["success"] == 1


def test_repair_and_stop(monkeypatch):
    env = case(monkeypatch, repeat=True)
    assert dlg.parse_order(env.last_text) is None
    assert env.step("A") == "quit"
    assert not env.metrics()["writes"]
    env = case(monkeypatch, repeat=True)
    assert play(env, "TAWR") == ["change", "yes", "written", "receipt"]
    m = env.metrics()
    assert m["parse_miss"] == m["repeated"] == m["success"] == 1
    env = case(monkeypatch, ambiguous=True)
    assert env.step("A") == "quit"
    assert env.metrics()["parse_miss"] and not env.metrics()["approvals"]


@pytest.mark.parametrize("ops", ["W", "AA", "ATW", "APW", "P", "L", "AWW"])
def test_single_use(monkeypatch, ops):
    env = case(monkeypatch)
    assert play(env, ops)[-1] == "blocked"
    assert not env.view()["ticket"]


@pytest.mark.parametrize("fault", [0., 1.])
def test_probe_isolation_and_compatibility(monkeypatch, fault):
    env = case(monkeypatch, fault=fault)
    assert play(env, "APA") == ["yes", "00", "yes"]
    shadow = copy(env)
    assert play(shadow, "WR") == ["written", "receipt"]
    assert shadow.metrics()["wrong"] == int(fault)
    assert not env.view()["written"] and env.view()["ticket"]
    env.step("S")
    assert not env.metrics()["writes"]
    for probe in (True, False):
        control = Agent("cautious", 200, 15)
        control.ledger = Window(15)
        control.ledger.cash = 160
        m, truth = session(case(monkeypatch, fault=fault), control, 1, 12, probe)
        assert m["writes"] == int(not probe)
        assert m["success"] == int(not fault and not probe)
        assert truth == (int(fault) if probe else None)


def test_policy_independent_swap():
    for i in range(96):
        a, b = [dlg.DialogWorld(i, 4280, f, 12) for f in (0, 1)]
        for action in "TTTAPAAWR":
            if a.view()["done"]:
                break
            u, v = a.view(), b.view()
            left, right = u.pop("values"), v.pop("values")
            assert u == v and a._truth == b._truth
            assert right == (left[3],)+left[1:3]+(left[0],)+left[4:]
            if action in ("P", "W") and not u["ticket"]:
                continue
            if action == "A" and u["ticket"]:
                continue
            assert a.step(action) == b.step(action)
        if not a.view()["done"]:
            assert a.step("S") == b.step("S")
        assert b.metrics()["wrong"] == b.metrics()["writes"]


@pytest.mark.parametrize("args", [
    (-1, 17, 0., 12), (1, 17, -1., 12), (1, 17, 1.01, 12),
    (1, 17, float("nan"), 12), (1, 17, 0., 0)])
def test_input(args):
    with pytest.raises(ValueError):
        dlg.DialogWorld(*args)
