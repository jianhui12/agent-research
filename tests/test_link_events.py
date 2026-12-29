from copy import deepcopy
import json

import pytest

from dav.intent_probe import GIFT, draft, prefix
from dav.intent_scope import diff, ticket
from dav.link_events import events, pair
from dav.op_policy import say
from dav.tx_policy import receipt


def sample(form="brief", reply="Yes.", commit=True, edit=False, prepend=False,
           other=False, without_room=False):
    h = prefix()
    trace = []
    initial = draft(h)
    old = None
    if prepend:
        h.extend([("agent",say("Any other changes?")),("customer","Nothing else.")])
    if without_room:
        for _ in range(13):
            h.extend([("agent",say("Which order?")),("customer","#W1.")])
    if edit:
        old = ticket(h,initial,form)
        trace += [dict(kind="candidate",source="plan",index=len(h),action=initial),
                  dict(kind="disclose",index=len(h),version=old["scope"],form=form),
                  dict(kind="invalidated",index=len(h)+2)]
        h += [("agent",old["ask"]),("customer","Actually, return both shirt and pants to "+GIFT+".")]
    ref = draft(h)
    if other:
        ref["kwargs"]["payment_method_id"] = GIFT
    t = ticket(h,ref,form)
    trace += [dict(kind="candidate",source="plan",index=len(h),action=ref),
              dict(kind="redisclose" if old else "disclose",index=len(h),form=form,
                   version=t["scope"], changed=diff(old,t) if old else [])]
    h += [("agent",t["ask"]),("customer",reply)]
    if commit:
        trace.append(dict(kind="redeem",index=len(h)))
        order = dict(json.loads(h[6][1]),status="return requested",
                     return_items=ref["kwargs"]["item_ids"],
                     return_payment_method_id=ref["kwargs"]["payment_method_id"])
        h += [("agent",ref),("tool",json.dumps(order))]
        trace.append(dict(kind="receipt"))
        h += [("agent",receipt(h)),("customer","###STOP###")]
    return dict(hist=h,writes=int(commit),trace=trace,y=int(commit),reason="stop"), ref


@pytest.mark.parametrize("form", ["full","brief","dispatch"])
def test_complete_and_independent_acceptance_check(form):
    e, ref = sample(form)
    z = events(e,ref)
    assert z["exact_valid"] == z["redeemed"] == z["submitted"] == z["accepted"] == 1
    assert z["receipt"] == z["complete"] == z["strict"] == z["exact_disclosed"] == 1
    assert z["steps_left_sum"] == 14 and not z["after_stop"]
    e["hist"][-2] = ("agent",say("All done."))
    assert events(e,ref)["accepted"] and not events(e,ref)["receipt"]
    e["hist"][-3] = ("tool","Error: declined")
    assert events(e,ref)["submitted"] and not events(e,ref)["accepted"]


def test_reauthorization_and_version_audit():
    e, ref = sample(edit=True)
    z = events(e,ref)
    assert z["disclosed"] == 2 and z["disclosed_tasks"] == 1
    assert z["off_unresolved"] == z["changed_goods"] == z["changed_payment"] == 1
    assert z["revision_cue"] == z["invalidated"] == 1
    assert z["changed_both"] == z["changed_amount"] == z["renewed_complete"] == 1
    assert z["exact_complete"] and not z["initial_submitted"]
    for field,value in [("version",{}),("changed",[])]:
        bad = deepcopy(e)
        next(x for x in bad["trace"] if x["kind"]=="redisclose")[field] = value
        with pytest.raises(ValueError):
            events(bad,ref)


def test_stop_precedence_and_spurious_redeem():
    e, ref = sample(reply="Yes. ###STOP###")
    z = events(e,ref)
    assert z["yes_stop"] == z["after_stop"] == z["unlinked_writes"] == 1
    assert not z["valid"] and not z["complete"]
    e, ref = sample(reply="No. ###STOP###",commit=False)
    assert events(e,ref)["other_stop"] and not events(e,ref)["yes_stop"]
    e, ref = sample()
    e["trace"] = [x for x in e["trace"] if x["kind"] != "redeem"]
    z = events(e,ref)
    assert z["valid"] == 1 and not z["submitted"] and z["unlinked_writes"] == 1


def test_remaining_steps_and_timeout():
    e, ref = sample(commit=False,without_room=True)
    z = events(e,ref)
    assert z["steps_left_sum"] == z["no_room"] == z["approved_no_submit"] == 1
    e["hist"] = e["hist"][:-2]
    e["reason"] = "timeout"
    z = events(e,ref)
    assert z["undispatched"] == 1 and not z["disclosed"]


def test_matched_text_requires_identical_prefix_action_and_scope():
    e,ref = sample("dispatch")
    other,_ = sample("brief","Yes. ###STOP###",False)
    before = deepcopy((e,other))
    z = pair(e,other,ref)
    assert z["matched"] == z["exact_stop_saved"] == z["strict_win"] == 1
    assert z["left_accepted"] == z["exact_submit_gain"] == 1 and not z["right_submitted"]
    assert not z["left_stop"] and z["right_stop"] and not z["right_valid"]
    assert pair(other,e,ref)["strict_loss"] == 1
    assert pair(e,e,ref)["same_copy"] == 1 and before == (e,other)
    for field,c in (("prior_divergence",sample(prepend=True)[0]),
                    ("different_plan",sample(other=True)[0]),
                    ("no_pair",dict(other,trace=[]))):
        stats = pair(e,c,ref)
        assert stats[field] == 1 and not stats["matched"] and not stats["strict_win"]
