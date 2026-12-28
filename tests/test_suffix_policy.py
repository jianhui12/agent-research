"""Synthetic mechanisms only. No task labels or private instructions."""
import itertools
import json
import math

import pytest

from dav.op_policy import action, admissible
from dav.suffix_policy import Need, score, visible_plan, POLICIES


def need(q):
    return Need("pending", q)


def test_opportunity_cost_reverses_local_review():
    xs = [need(.64), need(.26)]
    local, full = score(xs[:1], 12, 9), score(xs, 12, 9)
    assert local.review and not full.review
    assert full.index == 1 and full.defer > full.skip > full.now
    assert not score(xs, 7, 6).review
    assert score(xs, 7, 6).index == -1
    assert score(xs, 7, 6).skip > 0


def test_exit_changes_slot_with_same_quality_and_slack():
    xs = [need(.46), need(.56)]
    full = score(xs, 12, 9)
    assert not full.review and full.index == 1
    assert full.defer == pytest.approx(.042305, abs=1e-6)
    assert score(xs, 12, 9, exits=False).review
    assert score(xs[:1], 12, 9).review


def test_exit_and_deadline_are_distinct():
    x = [need(.64)]
    assert score(x, 12, 8).review
    assert not score(x, 12, 8, survival=.1).review
    assert not score(x, 12, 8, clarification=0).review
    assert not score(x, 4., 8).review
    assert not score(x, 12, 3).review
    assert score(x, 4., 3, clock=False).review
    assert not score(x, 12, 2, exits=False).review
    assert not score([need(.9)], 12, 12).review


def test_zero_and_extra_read():
    assert score([need(0), need(1)], 20, 18).review
    assert not score([need(0), need(0)], 20, 18).review
    assert score([Need("unread", .56, 1)], 12, 4).steps == 4


@pytest.mark.parametrize("values", [[], [need(-.1)], [need(1.1)], [Need("x", .5, -1)]])
def test_invalid(values):
    with pytest.raises(ValueError):
        score(values, 10, 7)


def test_linear_score_against_explicit_enumeration():
    for n in range(1, 4):
        for q in itertools.product([0., .26, .64, 1.], repeat=n):
            for t, b in ((4., 3), (7., 8), (20., 18)):
                c = (5/12)**n * (23/26)**(n-1)
                base = 2.8 + 3.7*(n-1)
                plain = c * math.prod(q) * (t >= base and b >= 3*n)
                by_slot = []
                for j, item in enumerate(q):
                    quality = math.prod(q[:j]+q[j+1:]) * (.97*item + .35*(1-item))
                    mass = 0.
                    for delay, extra, prob in [(1.5, 0, .75), (3.3, 1, .25*23/26)]:
                        if t >= base+delay and b >= 3*n+extra:
                            mass += prob
                    by_slot.append(c*quality*mass-.015*(5/12*23/26)**j)
                s = score(list(map(need, q)), t, b)
                assert s.now == pytest.approx(by_slot[0])
                assert s.skip == pytest.approx(plain)
                assert s.defer == pytest.approx(max([plain]+by_slot[1:]))


def setup(text):
    profile = dict(user_id="u", orders=["#W1", "#W2"])
    order = dict(order_id="#W1", user_id="u", status="pending",
                 items=[dict(name="shirt", item_id="1", product_id="p")])
    h = [("customer", text),
         ("agent", action("find_user_id_by_email", email="u")), ("tool", "u"),
         ("agent", action("get_user_details", user_id="u")), ("tool", json.dumps(profile)),
         ("agent", action("get_order_details", order_id="#W1")), ("tool", json.dumps(order))]
    pay = action("modify_pending_order_payment", order_id="#W1", payment_method_id="p")
    return h, pay


def test_visible_effects_and_locked_order():
    h, pay = setup("Change payment and shirt on #W1")
    assert admissible(h, pay)
    assert [s.kind for s in visible_plan(h, pay)] == [pay["name"], "modify_pending_order_items"]
    items = action("modify_pending_order_items", order_id="#W1", payment_method_id="p",
                   item_ids=["1"], new_item_ids=["2"])
    assert not visible_plan(h, items)
    result = dict(order_id="#W1", user_id="u", status="pending")
    h += [("agent", pay), ("tool", json.dumps(result))]
    assert not visible_plan(h, items)
    result["payment_history"] = [{}, dict(transaction_type="payment", payment_method_id="p")]
    h += [("agent", pay), ("tool", json.dumps(result))]
    assert len(visible_plan(h, items)) == 1


def test_other_order_retired_only_on_evidence():
    h, pay = setup("Change #W1 and #W2")
    assert visible_plan(h, pay)[1].reads == 1
    wrong = dict(order_id="#W2", user_id="other", status="cancelled")
    cancel = action("cancel_pending_order", order_id="#W2", reason="no longer needed")
    h += [("agent", cancel), ("tool", json.dumps(wrong))]
    assert len(visible_plan(h, pay)) == 2
    h += [("agent", cancel), ("tool", json.dumps(dict(wrong, user_id="u")))]
    assert len(visible_plan(h, pay)) == 1
    for text in ["Change #W1 and #W3", "Change #W1 but not #W2"]:
        assert len(visible_plan(*setup(text))) == 1


def test_parent_approval_gate_and_same_prefix():
    h, pay = setup("Change payment and shirt on #W1")
    outcomes = {}
    for arm, cls in POLICIES.items():
        agent = cls([], "", None)
        agent.clock = lambda: 15.
        outcomes[arm] = agent.allocate(h, pay)
        assert agent.trace[-1]["kind"] == "suffix" and agent.ticket is None
        agent.plan = lambda hist, left: pay
        ask = agent.run(h, agent.clock)
        assert ask["name"] == "respond" and agent.ticket[2] == pay
        agent.plan = lambda hist, left: action("respond", content="Please clarify")
        changed = h + [("agent", ask), ("customer", "Yes, but use a different card")]
        assert agent.run(changed, agent.clock)["name"] == "respond"
        assert not agent.ticket
    assert outcomes["local30"] and outcomes["fixed30"] and not outcomes["v30"]
