from dataclasses import FrozenInstanceError

import pytest

from dav.stream_world import Law, StreamWorld


def make(k, budget=12, mute=1., **params):
    law = dict(probs=tuple(float(i == k) for i in range(4)), mute=(mute,)*4,
               theta=(0.,), quit=0., rate=0.)
    law.update(params)
    return StreamWorld(0, 137, Law(**law), budget)


def fixed(world, reply=.1, exit_u=.9):
    world._draw = lambda channel, n: (exit_u, reply)
    return world


def test_disclosure_is_separate_from_approval_and_score():
    a = fixed(make(0))
    b = fixed(make(2))
    assert set(a.view()) == {"values", "version", "left", "ticket", "written", "done"}
    with pytest.raises(RuntimeError):
        b.metrics()
    for action in "PAWR":
        assert a.view() == b.view()
        assert a.step(action) == b.step(action)
    assert a.metrics()["success"] == b.metrics()["wrong"] == 1
    assert a.metrics()["early"] == 0 and b.metrics()["early"] == 1
    assert b.metrics()["stale"] == 0


def test_three_revisions_two_amendments_and_a_control():
    w = fixed(make(3, budget=9, rate=1.))
    seen = [w.view()["values"]]
    for action, reply in zip("AVCAVVAWR", ["amend", "change", "fixed", "amend",
                                            "change", "change", "yes", "written", "receipt"]):
        assert w.step(action) == reply
        if reply in ("change", "amend"):
            seen.append(w.view()["values"])
            assert not w.view()["ticket"]
    assert len(set(seen)) == 6 and w.view()["version"] == 5
    assert seen[0][6] == 0 and seen[-1][6] == 2
    assert sum(x != y for x, y in zip(seen[0][:6], seen[-1][:6])) == 3
    m = w.metrics()
    assert m["controls"] == 1 and m["changes"] == m["checks"] == m["initial"] == 3
    assert m["offers"] == m["approvals"] == 3
    assert m["steps"] == 9 and m["stale"] == m["blocked"] == 0
    for event in ("double", "double_ok", "amended", "amended_ok", "after_yes",
                  "success", "receipt", "early", "repeat"):
        assert m[event] == 1
    assert all(type(x) is int for x in m.values())


@pytest.mark.parametrize("prefix", ["", "A", "AA"])
def test_delivery_amendment_alone_does_not_create_an_invalid_product(prefix):
    w = fixed(make(0, rate=1.))
    for a in prefix:
        assert w.step(a) == "amend"
    assert w.step("C") == "blocked"
    assert not w.metrics()["controls"] and not w.metrics()["writes"]


@pytest.mark.parametrize("middle", ["V", "C", "P"])
def test_each_query_consumes_the_prior_ticket(middle):
    w = fixed(make(1))
    assert w.step("V") == "change" and w.step("A") == "yes"
    before = w.view()
    assert before["ticket"]
    assert w.step(middle) in ("clear", "fixed", "same")
    assert w.view() == dict(before, left=before["left"]-1, ticket=False)
    assert w.step("W") == "blocked"
    assert w.metrics()["blocked"] and not w.metrics()["writes"]


def test_active_quit_censor_and_control_are_about_the_current_order():
    w = fixed(make(2, censor=1.))
    assert w.step("A") == "quit" and w.metrics()["offers"] == 1
    w = make(1, censor=.25)
    responses = iter([(.9, .01), (.1, .01), (.1, .01)])
    w._draw = lambda channel, n: next(responses)
    assert [w.step(a) for a in "VCAWR"] == ["change", "fixed", "yes", "written", "receipt"]
    assert w.metrics()["success"] and not w.metrics()["quit"]


def test_reference_and_live_share_turn_but_disagreement_is_possible():
    def probe(second, control):
        w = make(2, theta=(0., 1.), control=control)
        draws = []

        def draw(channel, n):
            draws.append((channel, n))
            return .8, .70

        w._draw = draw
        events = [w.step(a) for a in "V"+second+"V"]
        assert draws == [("V", 1), ("V", 2), ("V", 3)]
        return events, w.view()["version"]

    assert probe("C", None) == (["change", "clear", "clear"], 1)
    assert probe("C", (0.,)) == (["change", "fixed", "clear"], 1)
    assert probe("V", (0.,)) == (["change", "clear", "clear"], 1)


@pytest.mark.parametrize("theta,reply,expected", [
    (0., .929, "change"), (0., .935, "clear"), (0., .96, "unsure"),
    (1., .459, "change"), (1., .60, "clear"), (1., .92, "unsure")])
def test_verification_probabilities(theta, reply, expected):
    w = fixed(make(1, theta=(theta,)), reply)
    assert w.step("V") == expected


def test_seeded_pairing_preserves_shared_prefix_and_action_randomness():
    for i in range(32):
        law = Law((0., 0., 1., 0.), (1.,)*4, (.1, .7), quit=0., rate=0.)
        a = StreamWorld(i, 137, law, 4)
        b = StreamWorld(i, 137, law, 7)
        assert a.view()["values"] == b.view()["values"]
        assert [a.step("V") for _ in range(3)] == [
            r for r in [b.step(x) for x in "PVAPVPV"] if r not in ("same", "yes")]
        assert a.view()["values"] == b.view()["values"]


def test_budget_cannot_grant_a_free_receipt_or_reactivate_old_approval():
    w = make(0, budget=2)
    assert [w.step(a) for a in "AWR"] == ["yes", "written", "blocked"]
    assert w.metrics()["writes"] and not w.metrics()["success"]
    w = make(0, rate=1.)
    assert w.step("A") == "amend" and w.step("W") == "blocked"
    assert not w.metrics()["writes"]


def test_law_is_immutable_and_probabilities_are_validated():
    data = [1., 0., 0., 0.]
    x = Law(data, (0.,)*4, (.2,))
    data[0] = 0.
    assert x.probs[0] == 1.
    with pytest.raises(FrozenInstanceError):
        x.rate = .5
    for params in (dict(theta=()), dict(mute=(.5,)), dict(mute=((.5,),)*4), dict(control=(1.1,)),
                   dict(censor=1., quit=.1), dict(probs=(1.,)*4), dict(rate=float("nan"))):
        with pytest.raises(ValueError):
            Law(**(dict(probs=(1., 0., 0., 0.), mute=(0.,)*4, theta=(0.,)) | params))
