from dataclasses import FrozenInstanceError

import pytest

from dav.panel_world import Law, World


def order(k=1, budget=14, **options):
    params = dict(old=tuple(int(j == k) for j in range(4)), fresh=0., quit=0., amend=0.,
                  detect=(1., 1.), false=(0., 0.), blind=0., dropout=(0., 0.),
                  slow=(0., 0.), lost=0., delay=1)
    params.update(options)
    return World(7, 137, Law(**params), budget)


def play(w, actions):
    return [w.step(op) for op in actions]


@pytest.mark.parametrize("bad", [dict(old=(1,)), dict(sensitivity=()), dict(detect=(.7,)),
                                 dict(false=(.1, 2.)), dict(slow=(0., -.2)), dict(dropout=1.),
                                 dict(blind=float("nan")), dict(delay=0), dict(delay=True),
                                 dict(hide=-1.), dict(false_gold=2.), dict(lost=.6, more_lost=.5)])
def test_invalid_law(bad):
    with pytest.raises(ValueError):
        Law(**bad)


def test_defensive_copy():
    xs = [0., 1.]
    law = Law(detect=xs, sensitivity=xs)
    xs.clear()
    assert law.detect == law.sensitivity == (0., 1.)
    with pytest.raises(FrozenInstanceError):
        law.delay = 3


def test_common_miss_has_same_public_state_as_correct_and_does_not_fix():
    clean, dirty = order(0), order(3, blind=1.)
    for w in (clean, dirty):
        with pytest.raises(RuntimeError):
            w.reference()
        assert play(w, "AP") == ["yes", "00"]
        assert set(w.view()) == {"values", "version", "ticket", "left", "written", "done"}
        assert not w.view()["ticket"] and w.view()["version"] == 0
        with pytest.raises(RuntimeError):
            w.metrics()
    assert clean.view() == dirty.view()
    assert clean.reference() == (1, "clean") and dirty.reference() == (1, "bad")
    assert play(clean, "AWR") == play(dirty, "AWR") == ["yes", "written", "receipt"]
    a, b = clean.metrics(), dirty.metrics()
    assert a["success"] == b["wrong"] == b["both_clear_bad"] == 1
    assert a["both_clear_bad"] == 0 and a["panel_clear"] == b["panel_bad"] == 1


def test_slow_missing_and_order_of_judges():
    w = order(slow=(1., 1.), dropout=(1., 0.))
    assert play(w, "APLL") == ["yes", "??", "?1", "blocked"]
    assert w.metrics()["waits"] == 1 and not w.metrics()["panel_clear"]
    w = order(0, false=(1., 0.), blind=1., slow=(0., 1.))
    assert play(w, "APLS") == ["yes", "1?", "10", "stop"]
    assert not w.metrics()["panel_bad"]


def test_00_only_counts_if_seen_and_each_panel_counts_once():
    w = order(blind=1., slow=(1., 0.))
    assert play(w, "APAPLAPLS") == ["yes", "?0", "yes", "?0", "00", "yes", "?0", "00", "stop"]
    m = w.metrics()
    assert m["panels"] == m["panel_bad"] == 3
    assert m["panel_clear"] == m["both_clear_bad"] == m["waits"] == 2
    assert m["steps"] == 9 and not m["audits"]


@pytest.mark.parametrize("ops", ["I", "V", "P", "L", "AI", "APW", "APL", "ATP", "APP"])
def test_forbidden_actions_or_bad_timing(ops):
    w = order()
    assert play(w, ops)[-1] == "blocked"
    assert w.metrics()["blocked"] and not w.metrics()["writes"]


def test_wait_not_available_after_intervening_action():
    w = order(dropout=(1., 0.))
    assert play(w, "APAL") == ["yes", "?1", "yes", "blocked"]


@pytest.mark.parametrize("k,opts,expected", [
    (1, dict(hide=1.), "clean"), (0, dict(false_gold=1.), "bad"),
    (1, dict(more_lost=1., hide=1.), "missing"), (0, dict(more_lost=1.), "clean"),
    (0, dict(lost=1., false_gold=1.), "missing")])
def test_reference_corruption_and_last_step_panel(k, opts, expected):
    w = order(k, budget=2, **opts)
    play(w, "AP")
    assert w.view()["done"] and w.reference() == (1, expected)
    assert w.metrics()["panel_bad"] == int(k > 0)
    assert not w.metrics()["missing"] and not w.metrics()["quit"]


def test_reference_read_cannot_change_trajectory():
    a, b = (World(51, 137, Law(quit=0., amend=0., delay=37), 12) for _ in range(2))
    for op in "APTAPAWR":
        assert a.step(op) == b.step(op)
        if op == "P":
            lag, label = a.reference()
            assert 1 <= lag <= 37 and a.reference() == (lag, label)
        assert a.view() == b.view()
    assert a.metrics() == b.metrics()


def test_t_invalidates_reference_even_when_new_goal_remains_hidden():
    w = order(0, sensitivity=(0.,), fresh=1.)
    w._draw = lambda channel, n: (.9, 0., .5, .5)
    assert play(w, "AP") == ["yes", "00"] and w.reference() == (1, "clean")
    assert w.step("T") == "clear" and w.view()["version"] == 0
    with pytest.raises(RuntimeError):
        w.reference()
    assert play(w, "AP") == ["yes", "11"] and w.reference() == (1, "bad")
    play(w, "S")
    assert w.metrics()["fresh"] == w.metrics()["panel_bad"] == 1


def test_shipping_preserves_original_reference():
    w = order(0, amend=.5)
    w._draw = lambda channel, n: (.99, .01 if channel == "A" and n in (2, 3) else .99, .7, .7)
    assert play(w, "AP") == ["yes", "00"] and w.reference() == (1, "clean")
    assert play(w, "AA") == ["amend", "amend"] and w.view()["version"] == 2
    assert w.reference() == (1, "clean")
    assert play(w, "AWR") == ["yes", "written", "receipt"]
    assert w.metrics()["double_ok"] == 1
