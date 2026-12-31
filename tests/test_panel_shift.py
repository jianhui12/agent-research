import pytest

from dav.panel_shift import ShiftWorld


def customer(k, law="switch", blind=None, budget=16):
    for i in range(4096):
        w = ShiftWorld(i, 137, law, budget)
        if len(w._old) == k and (blind is None or w._blind == blind):
            return w
    raise AssertionError("customer not found")


def script(w, *, reroute=False, slow=False, silent=False, answer=.01,
           birth=.99, detect=.99, lost=.99, flip=.5):
    def draw(kind, n):
        if kind == "A":
            return (.99, .01 if reroute and n in (2, 3) else .99)
        if kind == "P":
            return (answer, answer, .0 if silent else .99, .99, .99, .99,
                    .0 if slow else .99, .6)
        if kind == "T":
            return (.99, birth, detect)
        if kind == "sample":
            return (.125, .75, lost, flip, .0, .0, .0, .0)
        raise AssertionError(kind)
    w._rng = draw


def act(w, seq):
    return [w.step(op) for op in seq]


def test_profile_and_shift_boundaries():
    for i in (0, 127, 128, 511, 512, 1023, 1024, 1536):
        steady, switch, tainted = (ShiftWorld(i, 137, law, 9)
                                   for law in ("cluster", "switch", "tainted"))
        assert steady.view() == switch.view() == tainted.view()
        assert steady._old == switch._old == tainted._old
        assert switch._shock == tainted._shock == bool((i//512) % 2)
        assert not steady._shock
        assert set(switch.view()) == {"values", "version", "ticket", "left", "written", "done"}
        assert len(switch.view()["values"]) == 7


def test_tainted_differs_only_in_reference_at_identical_actions():
    for i in (3, 96, 504, 530, 910, 1010, 1035):
        x, y = (ShiftWorld(i, 137, law, 13) for law in ("switch", "tainted"))
        result = ""
        for op in "TAPLAWR":
            if x.view()["done"]:
                break
            if op == "L" and "?" not in result:
                continue
            result = x.step(op)
            assert result == y.step(op) and x.view() == y.view()
            if op == "P" and result != "blocked":
                assert x.reference()[0] == y.reference()[0]
        if not x.view()["done"]:
            assert x.step("S") == y.step("S")
        assert x.metrics() == y.metrics()


def test_blindness_persists_late_clear_counted_once_per_observed_panel():
    w = customer(1, blind=True)
    script(w, slow=True)
    assert act(w, "APLAPAPLAWR") == ["yes", "??", "00", "yes", "??", "yes", "??",
                                      "00", "yes", "written", "receipt"]
    m = w.metrics()
    assert m["waits"] == m["panel_clear"] == m["both_clear_bad"] == 2
    assert m["panels"] == m["panel_bad"] == 3
    assert m["wrong_old"] == m["wrong"] == 1 and not m["stale"]


def test_permanent_dropout_cannot_be_resolved_by_waiting_twice():
    w = customer(1, blind=False)
    script(w, silent=True, slow=True)
    assert act(w, "APLL") == ["yes", "??", "?1", "blocked"]
    assert w.metrics()["waits"] == 1


@pytest.mark.parametrize("seq", ("I", "V", "P", "L", "APW", "APL", "APAL", "ATW", "AWW"))
def test_no_reuse_or_unavailable_action(seq):
    w = customer(0)
    script(w)
    assert act(w, seq)[-1] == "blocked"
    assert w.metrics()["blocked"] and not w.metrics()["success"]


@pytest.mark.parametrize("law", ("cluster", "switch"))
def test_reference_detection_and_loss(law):
    w = customer(2, law)
    script(w, flip=.081)
    with pytest.raises(RuntimeError):
        w.reference()
    act(w, "AP")
    assert w.reference() == (13, "bad")
    assert w.reference() == (13, "bad")
    with pytest.raises(RuntimeError):
        w.metrics()
    script(w, lost=.03)
    act(w, "AP")
    assert w.reference() == (13, "missing")


def test_bad_reference_can_be_corrupted_without_repair():
    w = customer(1, "tainted", budget=2)
    script(w, lost=.03, flip=.92)
    act(w, "AP")
    assert w.reference() == (13, "clean")
    assert w.metrics()["panel_bad"] == 1 and w.metrics()["panels"] == 1


def test_wrong_origin_and_reference_validity_after_requery():
    w = customer(0)
    script(w, birth=.0, answer=.99)
    act(w, "AP")
    assert w.reference() == (3, "clean")
    assert w.step("T") == "clear" and w.view()["version"] == 0
    with pytest.raises(RuntimeError):
        w.reference()
    act(w, "AP")
    assert w.reference() == (13, "bad")
    assert act(w, "AWR") == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["wrong_new"] == m["fresh"] == m["both_clear_bad"] == 1
    assert m["wrong_old"] == 0


def test_shipping_only_reauthorization_preserves_panel_target():
    w = customer(3)
    script(w, reroute=True, birth=.0, detect=.0, answer=.99)
    assert act(w, "TTTTTAP") == ["change"]*5+["yes", "00"]
    assert w.reference() == (3, "clean")
    assert act(w, "AAAWR") == ["amend", "amend", "yes", "written", "receipt"]
    assert w.reference() == (3, "clean") and w.view()["version"] == 7
    m = w.metrics()
    assert m["double_ok"] == m["success"] == m["first_change"] == 1
    assert m["initial"] == 3 and m["fresh"] == 2 and m["changes"] == 5
