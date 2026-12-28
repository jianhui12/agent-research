from copy import deepcopy
import pytest

from dav.conflict_audit import compare, detail, panel_stats
from dav.intent_probe import GIFT, draft, prefix
from dav.intent_scope import ticket
from dav.op_policy import say
from dav.tx_policy import key


def episode():
    h = prefix()
    first = draft(h)
    second = draft(h+[("customer", GIFT)])
    i = len(h)
    panel = dict(kind="panel", index=i, primary=first, second=second,
                 ground=[second], pool=[first,second], chosen=None)
    h += [("agent",say("Which card?")), ("customer",GIFT)]
    t = ticket(h, second)
    events = [panel, dict(kind="candidate", index=i, action=second, source="alt"),
              dict(kind="conflict", index=i, field="payment_method_id"),
              dict(kind="resolved", index=i+2, action=second),
              dict(kind="candidate", index=i+2, action=second, source="plan"),
              dict(kind="disclose", index=i+2, version=t["scope"]),
              dict(kind="redeem", index=i+4)]
    h += [("agent",t["ask"]),("customer","Yes."),("agent",second),("tool","ok")]
    return dict(hist=h,trace=events,writes=1,y=1,reason="stop",review=1,
                calls=[dict(role="propose",seconds=1.5)]), second


def test_union_does_not_double_count_and_resolution_is_not_consent():
    e, ref = episode()
    d = detail(e,[ref],True)
    assert d["all"]["ticket_ok"] == d["chain"]["strict"] == d["loss"]["success"] == 1
    assert d["cost"]["extra_s"] == 1.5
    assert d["first"]["added"] == d["first"]["added_both"] == 1
    assert d["first"]["primary"] == d["conflict"]["immediate_write"] == 0
    assert d["conflict"]["selected_exact"] == d["conflict"]["exact_chain_ok"] == 1
    e["hist"][-3] = ("customer","Yes. ###STOP###")
    assert detail(e,[ref],True)["all"]["ticket_fail"] == 1


def test_added_at_a_node_vs_missing_throughout_task():
    e, ref = episode()
    again = dict(e["trace"][0], index=len(prefix())+2, primary=ref)
    e["trace"].insert(4,again)
    first, ever, c = panel_stats(e,key(ref))
    assert first["primary"] == 0 and ever["primary"] == 1
    assert ever["added"] == 1 and not ever["new_to_task"]
    assert c["sent"] == c["exact_chain"] == 1


def test_stop_or_timeout_does_not_count_as_choice():
    e, ref = episode()
    e.update(hist=e["hist"][:len(prefix())+1]+[("customer","Yes. ###STOP###")],
             writes=0,y=0,trace=e["trace"][:3])
    _, _, c = panel_stats(e,key(ref))
    assert c["stop"] == c["sent"] == 1 and not c["resolved"]
    e.update(hist=prefix(),reason="timeout")
    _, _, c = panel_stats(e,key(ref))
    assert c["decided"] == 1 and not c["sent"]


def test_bad_pool_detected():
    e, ref = episode()
    e["trace"][0]["pool"].append(ref)
    with pytest.raises(ValueError):
        panel_stats(e,key(ref))
    e["trace"][0]["pool"][-1] = dict(ref,kwargs=dict(ref["kwargs"],order_id="#W2"))
    with pytest.raises(ValueError):
        panel_stats(e,key(ref))


def test_conflict_pair_requires_same_available_choices_and_prefix():
    e, ref = episode()
    d = detail(e,[ref],True)
    other = deepcopy(e)
    other["hist"][len(prefix())] = ("agent",say("I will check."))
    other["y"] = 0
    b = detail(other,[ref],True)
    assert compare(e,other,d,b)["ask_strict_win"] == 1
    other["trace"][0]["pool"].pop()
    assert not compare(e,other,d,b)["same_pool"]
    other["hist"][0] = ("customer","Different")
    assert not compare(e,other,d,b)["same_history"]
