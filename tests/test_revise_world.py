"""在可控的观测序列和真实生成核上分别检查授权账本与信息边界。"""
import pytest

from dav import revise_world as rw


def scripted(monkeypatch, k, replies, budget=9, mute=0):
    transcript = iter(replies)
    monkeypatch.setattr(rw, "prior", lambda model, band: tuple(
        int(i == 2*k+mute) for i in range(8)))

    def kernel(model, action, pending, silent):
        a, n, event = next(transcript)
        assert (action, pending, silent) == (a, n, mute)
        return {event: 1.}

    monkeypatch.setattr(rw, "kernel", kernel)
    return rw.World(8, 137, "base", 0, budget)


def test_three_changes_then_new_approval_is_required(monkeypatch):
    w = scripted(monkeypatch, 3, [
        ("A", 3, "yes"), ("V", 3, "change"), ("A", 2, "change"),
        ("P", 1, "change"), ("A", 0, "yes")])
    assert set(w.view()) == {"values", "band", "left", "version", "ticket",
                             "written", "done"}
    with pytest.raises(RuntimeError):
        w.metrics()
    assert w.step("A") == "yes" and w.view()["ticket"]
    changed = set()
    for version, action in enumerate("VAP", 1):
        old = w.view()["values"]
        assert w.step(action) == "change"
        v = w.view()
        assert v["version"] == version and not v["ticket"]
        edits = {i for i, (a, b) in enumerate(zip(old, v["values"])) if a != b}
        assert len(edits) == 1 and edits.isdisjoint(changed)
        changed.update(edits)
    assert [w.step(a) for a in "AWR"] == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["changes"] == m["initial"] == m["offers"] == 3
    assert m["approvals"] == 2 and m["steps"] == 7
    for key in ("early", "yes_revised", "after_yes", "success", "repeat",
                "writes", "receipt", "checks", "probes"):
        assert m[key] == 1
    assert m["stale"] == m["wrong"] == m["blocked"] == m["quit"] == 0
    assert all(type(x) is int for x in m.values())


def test_same_observations_and_approval_can_have_different_outcomes(monkeypatch):
    def run(k):
        w = scripted(monkeypatch, k, [("P", k, "same"), ("A", k, "yes")], mute=1)
        observations = [(w.view(), w.step(a)) for a in "PAWR"]
        return observations, w.metrics()
    no_change, good = run(0)
    silent, bad = run(2)
    assert no_change == silent
    assert good["success"] == 1 and bad["wrong"] == 1
    assert good["early"] == 0 and bad["early"] == 1
    assert not bad["success"] and not bad["stale"] and bad["receipt"]


@pytest.mark.parametrize("action,event", [
    ("P", "same"), ("V", "clear"), ("V", "unsure"), ("V", "change")])
def test_any_question_voids_prior_ticket(monkeypatch, action, event):
    w = scripted(monkeypatch, 1, [("A", 1, "yes"), (action, 1, event)])
    assert w.step("A") == "yes"
    assert w.step(action) == event and not w.view()["ticket"]
    assert w.step("W") == "blocked"
    m = w.metrics()
    assert m["blocked"] and not m["writes"] and not m["after_yes"]
    assert m["yes_revised"] == int(event == "change")


@pytest.mark.parametrize("field,value", [
    ("_version", 1), ("_left", 5), ("_values", (None,)*6)])
def test_ticket_is_bound_to_version_time_and_all_values(monkeypatch, field, value):
    w = scripted(monkeypatch, 0, [("A", 0, "yes")])
    assert w.step("A") == "yes"
    setattr(w, field, value)
    assert w.step("W") == "blocked" and not w.metrics()["writes"]


@pytest.mark.parametrize("actions", ["W", "R", "AA", "AWW", "AWV", "X"])
def test_illegal_actions_and_terminal_state(monkeypatch, actions):
    w = scripted(monkeypatch, 0, [("A", 0, "yes")])
    assert [w.step(a) for a in actions][-1] == "blocked"
    m = w.metrics()
    assert m["blocked"] and not m["success"] and m["steps"] == len(actions)
    assert w.step("A") == "blocked" and w.metrics() == m


def test_no_implicit_receipt_and_no_hidden_budget(monkeypatch):
    w = scripted(monkeypatch, 0, [("A", 0, "yes")], budget=1)
    assert w.step("A") == "yes" and not w.view()["ticket"]
    assert not w.metrics()["writes"]
    w = scripted(monkeypatch, 1, [("A", 1, "yes")], budget=2)
    assert [w.step(a) for a in "AW"] == ["yes", "written"]
    assert w.metrics()["wrong"] == 1 and w.metrics()["receipt"] == 0
    w = scripted(monkeypatch, 0, [("A", 0, "yes")], budget=2)
    assert [w.step(a) for a in "AW"] == ["yes", "written"]
    assert not w.metrics()["wrong"] and not w.metrics()["success"]


def test_only_approval_after_actual_revision_counts(monkeypatch):
    w = scripted(monkeypatch, 1, [("A", 1, "change"), ("A", 0, "yes")])
    assert [w.step(a) for a in "AAWR"] == ["change", "yes", "written", "receipt"]
    assert w.metrics()["success"] and not w.metrics()["after_yes"]
    w = scripted(monkeypatch, 0, [("A", 0, "yes"), ("V", 0, "clear"), ("A", 0, "yes")])
    assert [w.step(a) for a in "AVAWR"] == ["yes", "clear", "yes", "written", "receipt"]
    assert w.metrics()["approvals"] == 2 and not w.metrics()["after_yes"]


def test_quit_or_stop_interrupts_dialogue(monkeypatch):
    w = scripted(monkeypatch, 0, [("P", 0, "quit")])
    assert w.step("P") == "quit"
    assert w.metrics()["quit"] == 1 and w.metrics()["steps"] == 1
    w = scripted(monkeypatch, 1, [("A", 1, "yes")])
    assert w.step("A") == "yes" and w.step("S") == "stop"
    assert not w.metrics()["writes"] and not w.view()["ticket"]


def test_question_randomness_is_independent_of_interleaving(monkeypatch):
    monkeypatch.setattr(rw, "prior", lambda model, band: (1,)+(0,)*7)
    monkeypatch.setattr(rw, "kernel", lambda model, action, pending, mute:
                        {"same": 1.} if action == "P" else {"clear": .5, "unsure": .5})
    for i in range(20):
        a, b = (rw.World(i, 137, "base", 0, h) for h in (5, 7))
        assert [a.step("V") for _ in range(3)] == [
            e for e in [b.step(x) for x in "PVPVPV"] if e != "same"]


def test_replay_with_model_kernel():
    for i in range(32):
        a, b = (rw.World(i, 137, "base", i % 2, 7) for _ in range(2))
        for action in "PVAPVPA":
            assert a.view() == b.view()
            if a.view()["done"]:
                break
            assert a.step(action) == b.step(action)
        assert a.metrics() == b.metrics()
        assert not a.metrics()["blocked"]
        assert 0 <= a.metrics()["changes"] <= a.metrics()["initial"] <= 3
