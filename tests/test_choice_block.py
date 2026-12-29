"""受控日志检查。不调用模型，不把合成的历史作为交互结果。"""
import json
import pytest

from dav.choice_block import HOLD, bottleneck, inspect, envelope
from dav.intent_probe import prefix
from dav.intent_scope import ticket, diff
from dav.op_policy import action, say


def decision(h, mode):
    return dict(kind="decision44", action=mode, index=len(h), n=1,
                slots=10-len(h)//2, seconds=8., score=.4, baseline=mode, altered=False)


def flow(same=False, blocked=False):
    h = prefix()
    h[0] = ("customer", "Cancel order #W1 by mistake.")
    h[-1] = ("tool", json.dumps(dict(json.loads(h[-1][1]), status="pending")))
    old = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    new = old if same else action("cancel_pending_order", order_id="#W1", reason="no longer needed")
    t = ticket(h, old)
    trace = [decision(h, "offer"),
             dict(kind="candidate", index=len(h), action=old, source="plan"),
             dict(kind="disclose", index=len(h), version=t["scope"])]
    s = "I need to check." if same else "Actually, I no longer need it."
    h.extend([("agent", t["ask"]), ("customer", s)])
    trace.append(dict(kind="invalidated", index=len(h)))
    trace.extend([decision(h, "retry" if same else "renew"),
                  dict(kind="candidate", index=len(h), action=new, source="plan")])
    if blocked:
        trace.append(dict(kind="pause"))
        h.extend([("agent", HOLD), ("customer", "###STOP###")])
    else:
        u = ticket(h, new)
        trace.append(dict(kind="redisclose", index=len(h), changed=diff(t, u), version=u["scope"]))
        h.extend([("agent", u["ask"]), ("customer", "Yes.")])
        trace.extend([dict(kind="redeem", index=len(h)),
                      dict(kind="dispatch", index=len(h), issued=u["index"], version=u["scope"])])
        h.extend([("agent", new), ("tool", "{}")])
    return dict(hist=h, trace=trace, event=None, y=int(not blocked), reason="stop",
                writes=int(not blocked), flagged=0, limit=10), new


def test_same_action_different_digest_is_not_a_changed_transaction():
    e, ref = flow(same=True)
    z = inspect(e, ref, "v45")
    assert z["same"]["intent_only"] == z["same"]["fresh_accepted"] == 1
    assert z["same"]["retry_selected"] == 1 and "changed" not in z
    assert json.loads(json.dumps(z, allow_nan=False))["summary"]["strict"] == 1


def test_changed_transaction_needs_a_new_grant():
    e, ref = flow()
    z = inspect(e, ref, "v45")
    assert z["changed"]["fresh_strict"] == z["changed"]["renew_selected"] == 1
    assert z["initial"]["approved"] == 0 and z["changed"]["intent_only"] == 0
    e["hist"][-3] = ("customer", "Yes, but only if free.")
    with pytest.raises(ValueError):
        inspect(e, ref, "v45")


def test_renewal_suggestion_can_be_followed_by_a_pause():
    e, ref = flow(same=True, blocked=True)
    z = inspect(e, ref, "v45")
    c = z["decisions"]
    assert c["propose"] == 2 and c["sent"] == c["unsent"] == c["unsent_pause"] == 1
    assert c["unsent_repeat_plan"] == 1 and "same" not in z
    assert z["stage"]["no_approval"] == 1


def test_predecision_absorbing_pause_and_legacy_control():
    _, ref = flow()
    h = [("customer", "Hello."), ("agent", HOLD), ("customer", "Why?"),
         ("agent", HOLD), ("customer", "###STOP###")]
    e = dict(hist=h, trace=[dict(kind="pause"), dict(kind="pause")],
             y=0, reason="stop", limit=10, writes=0, flagged=0)
    z = inspect(e, ref, "v44")
    assert z["no_decision"]["slots_10"] == z["no_decision"]["repeated"] == 1
    assert z["pauses"]["repeats"] == z["pauses"]["room4"] == 1
    assert "no_decision" not in inspect(e, ref, "v43")
    h[-3] = ("customer", "Can you explain?")
    h.extend([("agent", say("Continue?"))])
    with pytest.raises(ValueError):
        inspect(e, ref, "v44")


def test_timeout_is_not_a_sent_proposal_or_visible_pause():
    e, ref = flow(same=True, blocked=True)
    e.update(hist=e["hist"][:-2], reason="timeout")
    z = inspect(e, ref, "fixed45")
    assert z["decisions"]["unsent_timeout"] == 1 and not z["pauses"]["pause_messages"]
    assert z["initial"]["disclosed"] == 1


def test_uninstrumented_plain_has_no_fabricated_decision_counts():
    _, ref = flow()
    e = dict(hist=[], trace=[], y=0, reason="timeout", limit=10, writes=0, flagged=0)
    z = inspect(e, ref, "plain")
    assert z["summary"]["timeout"] == 1 and set(z) == {"summary"}


def test_profile_bound_by_request_when_response_omits_internal_id():
    h=prefix()
    ref=action("return_delivered_order_items",order_id="#W1",item_ids=["101"],
               payment_method_id="credit_card_1111")
    data=json.loads(h[4][1])
    del data["user_id"]
    h[4]=("tool",json.dumps(data))
    assert bottleneck(h,ref,3)=="profile"
    assert bottleneck(h,ref,5)=="order"
    assert bottleneck(h,ref,None)=="read_complete"
    h[4]=("tool",json.dumps(dict(data,user_id="other_user")))
    assert bottleneck(h,ref,None)=="profile"


def test_selecting_single_complete_runs_cannot_merge_or_double_count():
    def path(y,offer=1,pool=1):
        return dict(strict=y,exact_approved_users=y,exact_users=offer,pooled=pool)
    values=dict(plain=dict(strict=0),v43=path(1),fixed44=path(0),v44=path(0,0))
    a=envelope(values,"v44")
    assert a["guarded_strict"]==a["all_strict"]==1 and a["generation_strict"]==0
    assert a["generation_exact_users"]==1 and a["uncovered"]==0
    values.update(plain=dict(strict=1),v43=path(0))
    assert envelope(values,"v44")["plain_only"]==1
    values.update(v44=path(1,0))
    with pytest.raises(ValueError):
        envelope(values,"v44")
