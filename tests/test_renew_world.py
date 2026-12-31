import pytest

from dav.renew_world import RenewWorld, _incident


def affected(start=8192, budget=12):
    for i in range(start, start+512):
        a, b = (RenewWorld(i, 137, law, budget) for law in ("normal", "tail"))
        if a._draft == a._truth and a._draft != b._draft:
            return a, b
    raise AssertionError("no affected customer")


def draws(w, *, delay=False, silence=False, birth=False, moves=False):
    def fixture(kind, n):
        if kind == "A":
            return (.99, .0 if moves and n in (2, 3) else .99)
        if kind == "T":
            return (.99, .0 if birth else .99, .99, .25)
        if kind == "P":
            return (.99, .99, .0 if silence else .99, .99, .0 if delay else .99, .99, .99, .99)
        if kind in ("ref-W", "ref-P"):
            return (.25 if kind == "ref-W" else .5, .99, .5)
        raise AssertionError(kind)
    w._draw = fixture


def play(w, seq):
    return [w.step(op) for op in seq]


def test_all_boundaries_and_field_isolation():
    for i in (0, 8191, 8192, 16383, 16384, 24575):
        assert not _incident(i, "normal")
        assert _incident(i, "recovery") == (8192 <= i < 16384)
        assert _incident(i, "tail") == (i >= 8192)
        w = RenewWorld(i, 137, "recovery", 12)
        assert set(w.view()) == {"values", "version", "ticket", "left", "written", "done"}
        assert len(w.view()["values"]) == 7
        with pytest.raises(RuntimeError):
            w.reference()
        with pytest.raises(RuntimeError):
            w.metrics()


def test_retained_target_and_clean_channel_with_wrong_invoice():
    normal, failed = affected()
    assert normal._truth == failed._truth
    assert sum(x != y for x, y in zip(normal.view()["values"], failed.view()["values"])) == 1
    for w in (normal, failed):
        draws(w, delay=True, moves=True)
        assert play(w, "TTAPL") == ["clear", "clear", "yes", "?0", "00"]
        assert not w.view()["ticket"] and w.reference() == (9, "clean")
        assert play(w, "AAAWR") == ["amend", "amend", "yes", "written", "receipt"]
        assert w.view()["version"] == 2 and w.reference() == (9, "clean")
        m = w.metrics()
        assert m["panel_clear"] == m["panels"] == m["waits"] == m["double"] == 1
        assert not m["stale"] and not m["blocked"]
    a, b = normal.metrics(), failed.metrics()
    assert a["success"] == a["double_ok"] == 1 and not a["panel_bad"]
    assert b["wrong_old"] == b["wrong"] == b["early"] == b["both_clear_bad"] == 1
    assert not b["wrong_new"] and not b["success"]


def test_fixed_actions_couple_every_public_reply_without_mocking():
    for i in range(8192, 8256):
        a, b = (RenewWorld(i, 137, law, 12) for law in ("normal", "recovery"))
        wait = False
        for action in "TTAPLTAWR":
            if a.view()["done"]:
                break
            if action == "L" and not wait:
                continue
            if action in ("P", "W") and not a.view()["ticket"]:
                continue
            if action == "R" and not a.view()["written"]:
                continue
            x, y = a.step(action), b.step(action)
            assert x == y
            if action == "P":
                wait = "?" in x
                if x != "blocked":
                    assert a.reference() == b.reference()
            if x == "written":
                assert a.reference() == b.reference()
        assert a._truth == b._truth


def test_recovery_restores_new_customer_import():
    for i in range(16384, 16448):
        base, fixed = (RenewWorld(i, 137, law, 9) for law in ("normal", "recovery"))
        assert base.view() == fixed.view()
        assert play(base, "TTTS") == play(fixed, "TTTS")
        assert base.metrics() == fixed.metrics()


def test_write_only_reference_without_receipt():
    a, b = affected(budget=2)
    for w in (a, b):
        draws(w)
        assert play(w, "AW") == ["yes", "written"]
        assert w.reference() == w.reference() == (5, "clean")
        assert w.metrics()["writes"] == 1 and not w.metrics()["receipt"]
    assert b.metrics()["wrong"] == 1 and not a.metrics()["success"]


def test_new_request_expires_panel_reference_before_direct_write():
    _, w = affected()
    draws(w, birth=True)
    assert play(w, "AP") == ["yes", "00"] and w.reference() == (9, "clean")
    assert w.step("T") == "clear"
    with pytest.raises(RuntimeError):
        w.reference()
    assert play(w, "AWR") == ["yes", "written", "receipt"]
    assert w.reference() == (5, "bad")
    m = w.metrics()
    assert m["wrong_old"] == m["wrong_new"] == m["wrong"] == m["fresh"] == 1


@pytest.mark.parametrize("seq", ("I", "V", "P", "L", "APW", "ATW", "APL", "AWW", "APAPW"))
def test_permit_and_timing(seq):
    w = RenewWorld(15, 137, "normal", 12)
    draws(w)
    assert play(w, seq)[-1] == "blocked" and not w.metrics()["success"]


def test_permanent_unavailability_cannot_be_polled_twice():
    w = RenewWorld(87, 137, "normal", 12)
    draws(w, silence=True)
    assert play(w, "APLL") == ["yes", "?0", "?0", "blocked"]
    assert w.metrics()["waits"] == 1 and w.metrics()["panel_clear"] == 0
