"""小型受控轨迹专测统计口径，不作为模型交互结果。"""
import json
from types import SimpleNamespace

import pytest

from dav.intent_probe import CARD, GIFT, SHIRT, PANTS, prefix
from dav.intent_scope import diff, ticket
from dav.lattice_audit import augment, divergence, inspect, pools, revoked
from dav.op_policy import action, say
from dav.tau_worker import G


def exchange(new=("1", "2"), old=("a", "b"), method=CARD, oid="#W1"):
    return action("exchange_delivered_order_items", order_id=oid, item_ids=list(old),
                  new_item_ids=list(new), payment_method_id=method)


def space(i, *choices):
    return dict(kind="space", index=i, choices=list(choices))


def fake(trace):
    h = [("customer", "test@example.invalid"), ("agent", say("Please clarify.")),
         ("customer", "ok"), ("agent", say("What else?")), ("customer", "thanks")]
    return dict(hist=h, trace=trace, writes=0, y=0, reason="timeout", limit=10)


def test_each_time_and_each_candidate_have_distinct_meanings():
    a, b, ref = exchange(("1", "x")), exchange(("y", "2")), exchange()
    c, _ = pools(fake([space(1, a), space(3, b)]), ref)
    assert c["across_rounds"] == c["item1"] == c["item2"] == 1 and not c["same_round"]
    c, _ = pools(fake([space(1, a, b)]), ref)
    assert c["same_round"] and not c["basket"]
    c, _ = pools(fake([space(1, a, exchange(method=GIFT))]), ref)
    assert c["basket"] and c["payment"] and not c["basket_payment"]
    c, _ = pools(fake([space(1, exchange(("2", "1"), ("b", "a")))]), ref)
    assert c["basket_payment"] and not c["exact"]
    c, _ = pools(fake([space(1, exchange(("2", "1")), exchange(oid="#W2"))]), ref)
    assert not c["item1"] and not c["item2"]
    with pytest.raises(ValueError):
        pools(fake([space(1, exchange(("1",)))]), ref)


def test_domain_coverage_is_neither_payment_nor_a_sent_offer():
    ref = exchange()
    def scope(i, b):
        return dict(kind="scope47", index=i, items=["a", "b"], domains=[["x", "1"], [b]],
                    width=2, gaps=1, conflicts=0, mode="test@example.invalid")
    trace = [scope(1, "3"), space(1), dict(kind="open_ask", index=1),
             dict(kind="action47", index=1, action="ask", left=10, reason="test@example.invalid"),
             scope(3, "2"), space(3, ref), dict(kind="candidate", index=3, source="plan", action=ref),
             dict(kind="action47", index=3, action="propose", left=9)]
    c, phases, timing = inspect(fake(trace), ref)
    assert c["domain_joint"] == c["domain_later"] == c["domain_to_plan"] == c["domain_to_pool"] == 1
    assert not c["domain_to_disclosure"] and c["proposal_unsent"] and c["question_sent"]
    assert c["next_exact"] == c["later_exact"] == c["pool_without_disclosure"] == 1
    assert timing["domain_item2"] == timing["exact"] == 2 and phases == {1: "ask"}
    assert "test@example.invalid" not in json.dumps((c, phases, timing))
    trace[-1]["left"] = 8
    with pytest.raises(ValueError):
        inspect(fake(trace), ref)


def renewal(same):
    h = prefix()
    old = action("return_delivered_order_items", order_id="#W1", item_ids=[SHIRT],
                 payment_method_id=CARD)
    new = old if same else action("return_delivered_order_items", order_id="#W1",
                                  item_ids=[SHIRT, PANTS], payment_method_id=CARD)
    t = ticket(h, old)
    trace = [space(len(h), old), dict(kind="candidate", index=len(h), source="plan", action=old),
             dict(kind="disclose", index=len(h), version=t["scope"])]
    answer = "I need to check." if same else "Actually, please include the pants too."
    h.extend([("agent", t["ask"]), ("customer", answer)])
    u = ticket(h, new)
    trace.extend([dict(kind="invalidated", index=len(h)), space(len(h), new),
                  dict(kind="candidate", index=len(h), source="plan", action=new),
                  dict(kind="redisclose", index=len(h), changed=diff(t, u), version=u["scope"])])
    h.extend([("agent", u["ask"]), ("customer", "Yes.")])
    trace.extend([dict(kind="redeem", index=len(h)),
                  dict(kind="dispatch", index=len(h), issued=u["index"], version=u["scope"])])
    h.extend([("agent", new), ("tool", "{}")])
    return dict(hist=h, trace=trace, writes=1, y=1, reason="stop", limit=10), new


def test_retry_and_renewal_are_disjoint_in_a_two_offer_history():
    e, ref = renewal(False)
    c, _, when = inspect(e, ref)
    assert c["renew_strict"] == c["first_exact_approved"] == 1 and not c["retry"]
    assert not c["expired_dispatch"] and when["disclosed"] == when["approved"] == 5
    assert when["accepted"] == 6 and not c["first_offer_exact"]
    e["trace"].append(dict(kind="invalidated", index=len(e["hist"])-2))
    assert inspect(e, ref)[0]["expired_dispatch"] == 1
    e, ref = renewal(True)
    c, _, when = inspect(e, ref)
    assert c["retry_strict"] and not c["renew"] and not c["first_exact_approved"]
    assert when["disclosed"] == 4 and when["approved"] == 5


def test_stop_and_withdrawal_can_occur_separately_or_together():
    assert not revoked("Yes. ###STOP###") and revoked("Never mind. ###STOP###")
    assert revoked("I don't want to cancel.") and not revoked("I no longer need this item.")
    e = fake([])
    e.update(hist=[("customer", "Do not proceed."), ("agent", exchange()), ("tool", "{}")],
             y=1, writes=1)
    c = inspect(e, exchange(), guarded=False)[0]
    assert c["after_withdrawal"] and not c["after_stop"] and "approved" not in c


def test_timed_out_question_and_unseen_payment_do_not_create_evidence():
    ref = action("cancel_pending_order", order_id="#W1", reason="no longer needed")
    e = fake([space(5, ref), dict(kind="open_ask", index=5),
              dict(kind="action47", index=5, action="ask", left=8)])
    c, phases, timing = inspect(e, ref)
    assert c["exact"] and c["question_unsent"] and timing["exact"] == 3
    assert not any(c[k] for k in ("ask", "answered", "payment_n", "two_n", "disclosed"))
    assert not phases


def test_first_actual_difference_and_aggregate_only():
    e, ref = renewal(False)
    p = dict(e, hist=e["hist"][:7], trace=[], writes=0, y=0)
    assert divergence(e, p, {7: "disclose"}, {}) == "disclose/end"
    assert divergence(p, e, {}, {7: "disclose"}) == "end/disclose"
    assert divergence(e, e, {}, {}) == "identical"
    e.update(calls=[dict(role="user", model=G)], steps=6)
    task = SimpleNamespace(actions=[SimpleNamespace(**ref)])
    label = dict(kind="ret", size=2, tight=True, second=False, revision=True, partial=True,
                 alternative=True)
    base = dict(n=1, strict=0, extra_effects_users=0)
    full = dict(base, strict=1, pool_exact_users=1, exact_disclosed_users=1, exact_valid_users=1)
    stats = dict(n=1, target="v47", arms=dict(plain=base, v47=full),
                 pairs=dict(plain=dict(strict=dict(wtl=[1, 0, 0]))))
    joined = augment([dict(arms=dict(plain=p, v47=e))], ["plain", "v47"], [task], [label], stats)
    z = joined["lattice"]
    assert z["divergence"]["plain"]["disclose/end"]["win"] == 1
    assert z["strata"]["revision/1"]["v47"]["renew_strict"] == 1
    out = json.dumps(joined, allow_nan=False, sort_keys=True)
    assert "#W1" not in out and "example.invalid" not in out and CARD not in out
    full["strict"] = 0
    with pytest.raises(ValueError):
        augment([dict(arms=dict(plain=p, v47=e))], ["plain", "v47"], [task], [label], stats)
