"""用固定的响应随机数构造可逐步核对的轨迹，不调用决策器。"""

import pytest

from dav.commit_world import World


def scripted(horizon=6, regime="standard", overrides=None, **channels):
    draws = {"risk": 0.2, "slot": 0.9, "delta": 0.1}
    draws.update(channels)
    cells = overrides or {}

    class Fixed(World):
        def _draw(self, channel, occurrence=0, field=0):
            return cells.get((channel, occurrence, field), draws.get(channel, 0.5))

    return Fixed(index=0, seed=137, regime=regime, horizon=horizon)


def play(world, *actions):
    return [world.step(a) for a in actions]


def test_visible_history_can_match_exactly_while_execution_outcome_differs():
    a, b = scripted(hidden=0.0), scripted(hidden=0.99)
    snapshot = a.view()
    assert set(snapshot) == {"values", "risk", "left", "version", "ticket", "written", "done"}
    assert snapshot["values"] == (1,) * 6
    snapshot["values"] = ()
    with pytest.raises(RuntimeError):
        a.metrics()
    for action, reply in zip(("offer", "write", "receipt"), ("approved", "written", "receipt")):
        assert a.view() == b.view()
        assert a.step(action) == b.step(action) == reply
    assert a.view() == b.view()
    assert a.metrics()["early"] == a.metrics()["wrong"] == 1
    assert a.metrics()["success"] == b.metrics()["wrong"] == 0
    assert b.metrics()["success"] == 1
    assert a.metrics()["stale"] == b.metrics()["stale"] == 0


def test_prior_grant_cannot_cover_a_revised_second_item():
    w = scripted(hidden=0, disclose_probe=0)
    assert play(w, "offer", "probe") == ["approved", "changed"]
    assert w.view()["values"] == (1, 1, 1, 1, 1, 2)
    assert w.view()["version"] == 1 and not w.view()["ticket"]
    assert play(w, "probe", "offer", "write", "receipt") == [
        "same", "approved", "written", "receipt"
    ]
    m = w.metrics()
    assert m["early"] == m["changed"] == m["success"] == 1
    assert m["approvals"] == 2 and m["wrong"] == 0


@pytest.mark.parametrize("follow, reply", [("probe", "changed"), ("probe", "same"), ("fill", "same")])
def test_any_intervening_question_revokes_ticket(follow, reply):
    w = scripted(hidden=0, disclose_probe=0 if reply == "changed" else 0.99)
    assert play(w, "offer", follow, "write") == ["approved", reply, "blocked"]
    assert w.metrics()["blocked"] == 1
    assert w.metrics()["writes"] == w.metrics()["stale"] == 0


def test_fill_may_be_partial_then_offer_can_reveal_but_does_not_approve():
    w = scripted(hidden=0, missing=0, disclose_offer=0, overrides={("answer", 1, 5): 0.99})
    assert w.step("fill") == "filled"
    assert w.view()["values"] == (1, 1, 1, 1, 1, None)
    assert play(w, "fill", "offer") == ["filled", "changed"]
    assert not w.view()["ticket"] and w.view()["version"] == 1
    assert play(w, "offer", "write", "receipt") == ["approved", "written", "receipt"]
    assert w.metrics()["success"] == 1 and w.metrics()["early"] == 0
    assert w.metrics()["n_missing"] == 6 and w.metrics()["approvals"] == 1


def test_probe_replies_same_can_mean_partial_or_full_answer():
    w = scripted(missing=0, overrides={("answer", 1, 3): 0.85})
    assert w.step("probe") == "same" and w.view()["values"].count(None) == 1
    assert w.step("probe") == "same" and None not in w.view()["values"]
    assert w.step("stop") == "stop"
    other = scripted(missing=0, overrides={("answer", 1, 3): 0.85})
    assert other.step("fill") == "filled" and None not in other.view()["values"]


@pytest.mark.parametrize("actions", [
    ("offer",), ("write",), ("receipt",), ("skip",), ("fill", "offer", "write", "write")
])
def test_invalid_transition_is_terminal_and_absorbing(actions):
    w = scripted(missing=0)
    assert play(w, *actions)[-1] == "blocked"
    before = w.metrics()
    assert before["success"] == 0 and before["blocked"] == 1
    assert before["writes"] == int(len(actions) == 4)
    assert w.step("receipt") == "blocked" and w.metrics() == before


@pytest.mark.parametrize("last_action", ["offer", "write"])
def test_exact_horizon_no_implicit_execution_or_auto_receipt(last_action):
    w = scripted(horizon=4)
    if last_action == "offer":
        assert play(w, "fill", "probe", "probe", "offer")[-1] == "approved"
    else:
        assert play(w, "fill", "probe", "offer", "write")[-1] == "written"
    assert w.view()["done"] and not w.view()["ticket"] and w.view()["left"] == 0
    assert w.metrics()["writes"] == int(last_action == "write")
    assert w.metrics()["success"] == w.metrics()["receipt"] == 0


def test_paired_stress_interventions():
    assert scripted(quit_offer=0.11).step("offer") == "approved"
    assert scripted(regime="rush", quit_offer=0.11).step("offer") == "quit"
    assert scripted(hidden=0, disclose_offer=0.1).step("offer") == "changed"
    assert scripted(regime="acquiescent", hidden=0, disclose_offer=0.1).step("offer") == "approved"
    for risk, expected in ((0.1, (0, 1)), (0.9, (1, 0))):
        pair = [scripted(regime=g, hidden=0.2, risk=risk) for g in ("standard", "shift")]
        assert pair[0].view() == pair[1].view()
        assert [w.step("stop") for w in pair] == ["stop", "stop"]
        assert tuple(w.metrics()["hidden"] for w in pair) == expected


def test_response_draws_indexed_by_occurrence_not_global_step():
    cells = {("disclose_offer", 1, 0): 0.99, ("disclose_offer", 2, 0): 0}
    a, b = (scripted(hidden=0, overrides=cells) for _ in range(2))
    assert b.step("fill") == "same"
    assert play(a, "offer", "offer") == play(b, "offer", "offer") == ["approved", "changed"]
    assert a.step("write") == b.step("write") == "blocked"


def test_real_draws_reproduce_across_horizons_at_common_prefix():
    for index in range(24):
        a, b = [World(index, 137, "standard", h) for h in (6, 8)]
        for action in ("fill", "probe", "offer", "stop"):
            assert a.step(action) == b.step(action)
            assert dict(a.view(), left=0) == dict(b.view(), left=0)
        assert a.metrics() == b.metrics()


@pytest.mark.parametrize("args", [
    (-1, 1, "standard", 4), (True, 1, "standard", 6), (0, 1, "standard", 5),
    (1, 1, "novel", 6), (1, "137", "rush", 8),
])
def test_rejects_bad_parameters(args):
    with pytest.raises(ValueError):
        World(*args)
