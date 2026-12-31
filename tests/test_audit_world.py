from dataclasses import FrozenInstanceError

import pytest

from dav.audit_world import Law, World


def order(k=0, fresh=0., sensitivity=(0.,), budget=16, **kwargs):
    law = Law(tuple(int(j == k) for j in range(4)), sensitivity, fresh, 0., **kwargs)
    return World(7, 137, law, budget)


def play(w, ops):
    return [w.step(op) for op in ops]


@pytest.mark.parametrize("args", [dict(old=(1.,)), dict(old=(.5, .5, .5, 0.)),
                                  dict(sensitivity=[]), dict(sensitivity=(1.1,)),
                                  dict(fresh=-.1), dict(quit=float("nan")),
                                  dict(amend=2), dict(missing=-1)])
def test_invalid_law(args):
    with pytest.raises(ValueError):
        Law(**args)


def test_frozen_and_blinded():
    xs = [0., 1.]
    law = Law(sensitivity=xs)
    xs.clear()
    assert law.sensitivity == (0., 1.)
    with pytest.raises(FrozenInstanceError):
        law.quit = .6
    a, b = order(), order(3, 1.)
    assert a.view() == b.view()
    assert set(a.view()) == {"values", "version", "left", "ticket", "written", "done"}
    assert len(a.view()["values"]) == 7
    assert a.step("V") == b.step("V") == "clear" and a.view() == b.view()
    with pytest.raises(RuntimeError):
        b.metrics()


@pytest.mark.parametrize("k,fresh,report", [(0, 0., "clean"), (0, 1., "new"),
                                           (3, 0., "old"), (3, 1., "both")])
def test_inspection_repairs_every_slot_once(k, fresh, report):
    w = order(k, fresh, amend=0.)
    assert play(w, "VVVAI") == ["clear"]*3+["yes", report]
    assert not w.view()["ticket"] and w.view()["version"] == int(report != "clean")
    assert play(w, "AWR") == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["success"] == m["audits"] == 1 and m["fresh"] == 2*fresh
    assert m["first_change"] == m["wrong"] == m["stale"] == 0
    assert m["early"] == (report != "clean")


def test_reapproval_obligatory_for_clean_and_corrected():
    for k in range(4):
        w = order(k, amend=0.)
        assert play(w, "AIW") == ["yes", "old" if k else "clean", "blocked"]
        assert w.metrics()["writes"] == 0
    assert order().step("I") == "blocked"
    w = order(amend=0.)
    assert play(w, "AVI") == ["yes", "clear", "blocked"]


def test_missing_and_dropout_are_distinct():
    w = order(2, missing=1., amend=0.)
    assert play(w, "AI") == ["yes", "missing"]
    m = w.metrics()
    assert m["missing"] == m["audits"] == 1 and m["writes"] == m["quit"] == 0
    assert w.step("A") == "blocked" and w.metrics() == m
    for op in "VTA":
        w = World(0, 137, Law(quit=1., fresh=1.), 9)
        assert w.step(op) == "quit" and w.metrics()["fresh"] == 0


def test_shared_randomness_but_different_new_intent_rate():
    a, b = order(fresh=1., amend=0.), order(fresh=1., amend=0.)
    assert a._draw("check", 1) == b._draw("check", 1)
    a._draw = b._draw = lambda op, n: (.99, .3, .4, .9)
    assert play(a, "VAWR") == play(b, "TAWR") == ["clear", "yes", "written", "receipt"]
    assert a.metrics()["wrong_new"] == b.metrics()["success"] == 1
    assert a.metrics()["fresh"] == 1 and b.metrics()["fresh"] == 0
    u, v = order(3, sensitivity=(0., 1.)), order(3, sensitivity=(0., 1.))
    assert play(u, "VTTS") == play(v, "TVVS") == ["clear", "change", "change", "stop"]
    assert u.view() == v.view() and u.metrics() == v.metrics()


def test_uniform_selection_after_birth_and_first_correction_origin():
    for select, expected in ((0., 1), (.49, 1), (.5, 2), (.99, 2)):
        w = order(1, 1., (1.,), amend=0.)
        w._draw = lambda op, n: (.9, .1, select, .5)
        assert play(w, "VAWR") == ["change", "yes", "written", "receipt"]
        m = w.metrics()
        assert m["first_change"] == expected
        assert (m["wrong_old"], m["wrong_new"]) == (int(expected == 2), int(expected == 1))


def test_mixed_error_without_receipt_and_two_amendments():
    w = order(1, 1., budget=3, amend=0.)
    assert play(w, "VAW") == ["clear", "yes", "written"]
    m = w.metrics()
    assert m["wrong_old"] == m["wrong_new"] == m["writes"] == m["wrong"] == 1
    assert not m["receipt"] and not m["success"]
    w = order(3, 1., (1.,), amend=1.)
    assert play(w, "VVVVVVAAAWR") == ["change"]*5+["clear", "amend", "amend", "yes",
                                                    "written", "receipt"]
    assert w.metrics()["double_ok"] == 1 and w.view()["version"] == 7


def test_only_new_queries_can_break_post_inspection_cleanliness():
    w = order(1, 1., amend=0.)
    assert play(w, "AIVAWR") == ["yes", "old", "clear", "yes", "written", "receipt"]
    assert w.metrics()["wrong_new"] and not w.metrics()["wrong_old"]


@pytest.mark.parametrize("budget", [0, -1])
def test_reject_empty_budget(budget):
    with pytest.raises(ValueError):
        order(budget=budget)
