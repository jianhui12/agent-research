import pytest

from dav.audit_second import World, _CODES, _invoice, _regime


KINDS = ("reverse", "bursts", "loss", "corrupt")


def sample(kind, errors):
    for i in range(2048, 6144):
        w = World(i, 137, kind, 16)
        if w._initial == errors:
            return w
    raise AssertionError("no suitable test customer")


def fix(w, *, create=.99, detect=.99, lost=.99, false_clear=.99, move=.99):
    def coins(lane, n):
        return {"Q": (.99, create, detect, .3), "A": (.99, move, .9, .8),
                "I": (lost, false_clear, .5, .9)}[lane]
    w._coins = coins


def act(w, seq):
    return [w.step(op) for op in seq]


def test_two_skus_cover_cart_space():
    assert len(set(_CODES)) == 3**6
    for code, digits in enumerate(_CODES):
        assert len(digits) == 6 and set(digits) <= {0, 1, 2}
        a, b, route = _invoice(code, 2)
        assert 0 <= a < 27 and 0 <= b < 27 and a+27*b == code and route == 2


@pytest.mark.parametrize("kind", KINDS)
def test_shock_boundaries_and_no_public_profile(kind):
    for i in (0, 2047, 2048, 6143, 6144, 8191):
        w = World(i, 137, kind, 9)
        assert w._mode == (kind if 2048 <= i < 6144 else "base")
        assert set(w.view()) == {"values", "version", "ticket", "left", "written", "done"}
        assert len(w.view()["values"]) == 7
        with pytest.raises(RuntimeError):
            w.metrics()
        if w._mode == "base":
            v = World(i, 137, "reverse", 9)
            assert w.view() == v.view()
            assert act(w, "VTS") == act(v, "VTS")
            assert w.metrics() == v.metrics()


def test_bursts_have_one_dark_segment_in_each_block():
    for start in range(2048, 6144, 128):
        dark = [i for i in range(start, start+128) if _regime("bursts", i, 137)[1:] == (0., 0.)]
        assert len(dark) == 32 and dark[-1]-dark[0] == 31


def test_reversed_ranking_and_genuine_new_goal():
    for k in (1, 0):
        v, t = sample("reverse", k), sample("reverse", k)
        fix(v, create=.12, detect=.5)
        fix(t, create=.12, detect=.5)
        assert act(v, "VS") == ["change", "stop"]
        assert act(t, "TS") == ["clear", "stop"]
        assert v.metrics()["fresh"] == 1 and t.metrics()["fresh"] == 0
        if k == 0:
            assert v.metrics()["first_change"] == 2


@pytest.mark.parametrize("kind", ("reverse", "bursts", "loss"))
@pytest.mark.parametrize("k,label", [(0, "new"), (3, "both")])
def test_accurate_audit_and_double_reauthorization(kind, k, label):
    w = sample(kind, k)
    fix(w, create=0., move=0.)
    assert act(w, "VVVAAAI") == ["clear"]*3+["amend", "amend", "yes", label]
    assert w.view()["version"] == 3 and not w.view()["ticket"]
    assert act(w, "AWR") == ["yes", "written", "receipt"]
    m = w.metrics()
    assert m["early"] == m["success"] == m["double_ok"] == m["audits"] == 1
    assert m["approvals"] == 2 and m["fresh"] == 2 and m["first_change"] == 0


def test_loss_is_selective_and_consumes_opportunity():
    clean, dirty = sample("loss", 0), sample("loss", 1)
    for w in (clean, dirty):
        fix(w, lost=.25)
    assert act(clean, "AIW") == ["yes", "clean", "blocked"]
    assert act(dirty, "AI") == ["yes", "missing"]
    assert dirty.metrics()["missing"] == dirty.metrics()["audits"] == 1
    assert not dirty.metrics()["quit"] and not dirty.metrics()["writes"]


def test_corrupt_false_negative_remains_wrong_despite_new_authorization():
    for false_clear, label, wrong in ((.90, "clean", 1), (.96, "both", 0)):
        w = sample("corrupt", 2)
        fix(w, create=0., false_clear=false_clear)
        assert act(w, "VAIAWR") == ["clear", "yes", label, "yes", "written", "receipt"]
        m = w.metrics()
        assert m["wrong_old"] == m["wrong_new"] == m["wrong"] == wrong
        assert m["success"] == 1-wrong and m["stale"] == m["blocked"] == 0


def test_permit_invalidated_and_writes_counted_before_receipt():
    w = sample("reverse", 2)
    fix(w)
    assert act(w, "ATI") == ["yes", "clear", "blocked"]
    w = World(17, 137, "reverse", 2)
    fix(w)
    assert act(w, "AW") == ["yes", "written"]
    assert w.metrics()["writes"] and not w.metrics()["receipt"] and not w.metrics()["success"]
