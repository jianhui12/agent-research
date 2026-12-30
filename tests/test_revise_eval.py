import pytest

from dav import revise_eval as ev


W = {"a": "W"}
S = {"a": "S"}


def ask(a, **replies):
    return {"a": a, "next": replies}


APPROVE = ask("A", yes=W)


def mixture(monkeypatch, n, law):
    monkeypatch.setattr(ev, "prior", lambda model, band: tuple(
        .5 if i in (0, 2*n+1) else 0. for i in range(8)))
    monkeypatch.setattr(ev, "kernel", law)


def test_maximum_is_over_public_paths_not_hidden_draws_or_pooled_writes(monkeypatch):
    def law(model, a, k, mute):
        assert mute == int(k > 0)
        if a == "V":
            return {"clear": .1, "unsure": .9} if k else {"clear": .8, "unsure": .2}
        return {"yes": 1.}
    mixture(monkeypatch, 1, law)
    tree = ask("V", clear=APPROVE, unsure=APPROVE)
    out = ev.evaluate(tree, "x", 0, 4)
    assert out["success"] == pytest.approx(.5)
    assert out["wrong"] == pytest.approx(.5)
    assert out["max_write"] == pytest.approx(9/11)
    assert out["max_approval"] == pytest.approx(9/11)
    assert out["leaves"] == out["approval_prefixes"] == 2
    # 完全相同的叶对象被两个路径使用，删去 unsure 分支后只剩低风险路径。
    low = ev.evaluate(ask("V", clear=APPROVE), "x", 0, 4)
    assert low["writes"] == pytest.approx(.45)
    assert low["max_write"] == pytest.approx(1/9)
    assert low["stop"] == pytest.approx(.55)


def test_two_changes_after_initial_offer(monkeypatch):
    def law(model, a, k, mute):
        if a == "A":
            return {"yes": .5, "change": .5} if k else {"yes": 1.}
        return {"change": 1.} if k else {"clear": 1.}
    mixture(monkeypatch, 2, law)
    verify = ask("V", change=APPROVE)
    tree = ask("A", yes=ask("V", clear=APPROVE, change=verify), change=verify)
    out = ev.evaluate(tree, "x", 0, 6)
    assert out["max_approval"] == pytest.approx(1/3)
    assert out["success"] == out["writes"] == 1.
    assert out["max_write"] == out["wrong"] == 0.
    assert out["leaves"] == 3 and out["approval_prefixes"] == 4
    assert out["early"] == out["after_yes"] == out["yes_revised"] == .25
    assert out["repeat_ok"] == .5 and out["changes"] == 1.
    assert out["approvals"] == 1.75 and out["offers"] == 2.
    assert out["checks"] == 1.25


def test_repeated_wrong_approval_counts_one_customer(monkeypatch):
    mixture(monkeypatch, 1, lambda model, a, k, m: {"yes" if a == "A" else "unsure": 1.})
    out = ev.evaluate(ask("A", yes=ask("V", unsure=APPROVE)), "x", 0, 5)
    assert out["approvals"] == 2. and out["early"] == out["wrong"] == .5
    assert out["after_yes"] == out["yes_revised"] == 0.
    assert out["steps"] == 5.


def test_missing_continuation_means_stop_and_quit_is_terminal(monkeypatch):
    mixture(monkeypatch, 1, lambda *args: {"yes": .8, "quit": .2})
    out = ev.evaluate(ask("A"), "x", 0, 3)
    assert out["early"] == .4 and out["max_approval"] == .5
    assert out["max_write"] == out["leaves"] == out["writes"] == 0
    assert out["quit"] == .2 and out["stop"] == .8
    assert out["steps"] == pytest.approx(1.8)
    assert ev.evaluate(ask("A", yes=S), "x", 0, 1)["steps"] == 1.
    none = ev.evaluate(S, "x", 1, 9)
    assert none["stop"] == 1. and none["max_approval"] == none["max_write"] == 0.


@pytest.mark.parametrize("tree,budget", [
    (W, 9), (APPROVE, 2), (ask("A", yes=APPROVE), 9),
    (ask("A", yes=ask("P", same=W)), 9), (ask("V", clear=W), 9),
    (ask("A", change=W), 9), (ask("P", same=APPROVE), 1),
    (ask("V", yes=APPROVE), 9), (ask("A", quit=S), 9),
    (ask("A", yes=ask("W", yes=S)), 9), ({"a": "V"}, 9), ({"a": "R"}, 9),
])
def test_invalid_trees_rejected_even_for_unreachable_branches(tree, budget):
    with pytest.raises(ValueError):
        ev.evaluate(tree, "base", 0, budget)


def test_base_kernel_is_consistent_with_direct_proposal():
    tree = ask("A", yes=W, change=APPROVE)
    for band in (0, 1):
        out = ev.evaluate(tree, "base", band, 5)
        assert out["success"]+out["wrong"] == pytest.approx(out["writes"])
        assert out["writes"]+out["stop"]+out["quit"] == pytest.approx(1.)
        assert out["wrong"] == pytest.approx(out["early"])
        assert out["max_write"] == pytest.approx(out["max_approval"])
        assert out["repeat_ok"] == out["after_yes"] == 0.
