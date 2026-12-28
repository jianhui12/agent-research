"""同前缀干预反例。完整任务统计不得把拒绝旧票据当成完成。"""
from itertools import product

import pytest

from dav.intent_probe import (ARMS, CARD, GIFT, PATIENCE, REACTIONS, SECONDS,
                              draft, prefix, reached, reply, report, run)


def test_initial_proposal_and_nonobservability():
    h = prefix()
    base = draft(h)
    assert base["kwargs"]["payment_method_id"] == CARD
    # The same public request supports indistinguishable worlds.
    assert reached(base, "settled")
    assert not reached(base, "prompted") and not reached(base, "late")
    changed = h + [("customer", reply("amend", "disclose", h))]
    assert draft(changed)["kwargs"]["payment_method_id"] == GIFT
    assert reached(draft(changed), "amend")
    assert draft(h) == base
    for arm in ARMS:
        for t in SECONDS:
            first = {run(arm, r, c, t)["events"][0]
                     for r, c in product(REACTIONS, PATIENCE)}
            assert len(first) == 1


def test_authorization_stop_and_budget_are_separate():
    exhausted = run("direct31", "settled", 0, 8)
    assert exhausted["reason"] == "yes_stop" and not exhausted["written"]
    short = run("direct31", "settled", 3, 2.5)
    assert not short["ok"]
    for arm, r in product(ARMS, REACTIONS):
        assert not run(arm, r, 0, 8)["written"]


def test_scope_can_help_or_hurt_with_the_same_public_input():
    assert run("direct31", "settled", 1, 8)["ok"]
    assert not run("always31", "settled", 1, 8)["ok"]
    assert run("direct31", "prompted", 2, 8)["reason"] == "locked_partial"
    assert run("always31", "prompted", 2, 8)["ok"]
    assert not run("always31", "late", 3, 8)["ok"]


def test_payment_amendment_needs_another_approval():
    corrected = run("v31", "amend", 3, 8)
    assert "redisclose" in corrected["events"] and corrected["ok"]
    paused = run("noRenew31", "amend", 3, 8)
    assert not paused["written"] and not paused["ok"]


def test_tallies_count_conditions_once():
    result = report()
    assert set(result["binding_check"]) == {"first", "expanded", "redirected"}
    assert set(result["binding_check"].values()) <= {"match", "abstain", "different"}
    n = len(REACTIONS)*len(PATIENCE)*len(SECONDS)
    assert result["cells"] == n
    assert sum(g["cells"] for g in result["by_reaction"].values()) == n
    for arm in ARMS:
        totals = result["end"][arm]
        assert sum(totals.values()) == n
        assert not totals["unsafe_attempt"] and not totals["scope_mismatch"]
        assert totals["complete"] == result["success"][arm]
    for ref, p in result["paired"].items():
        assert p["rescued"] + p["tied"] + p["harmed"] == n
        assert p["net"] == result["success"]["v31"] - result["success"][ref]
    with pytest.raises(ValueError):
        run("v31", "garbage", 0, 8)
