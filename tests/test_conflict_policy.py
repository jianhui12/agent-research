from copy import deepcopy
import json
import pytest
from dav.intent_probe import prefix, draft, CARD, GIFT
from dav.intent_scope import valid
from dav.op_policy import say, WRITES
from dav.conflict_policy import make, allowed
from dav.live_agent import M, Q


def setup(name="v34", ambiguous=True):
    h = prefix()
    if ambiguous:
        h[0] = ("customer", "Return my shirt on #W1.")
    a = draft(h)
    b = deepcopy(a)
    b["kwargs"]["payment_method_id"] = GIFT
    calls = []
    def model(role, model, messages, n, fmt):
        calls.append((role,model,messages[0]["content"]))
        return json.dumps(b)
    ag = make(name, [], "", model)
    ag.names.add(a["name"])
    ag.audit_candidates = True
    ag.actor = lambda hist,left: a
    return ag,h,a,b,calls


def append(h, msg, reply):
    assert msg["name"] == "respond"
    return h+[("agent",msg),("customer",reply)]


def test_complete_selection_then_fresh_approval():
    ag,h,a,b,calls = setup()
    q = ag.run(h,lambda:10)
    assert calls[0][:2] == ("propose",M)
    assert ag.ticket is None and ag.pending_choice and ag.trace[-1]["kind"] == "conflict"
    h = append(h,q,GIFT)
    disclose = ag.run(h,lambda:8)
    assert ag.ticket and GIFT in str(disclose) and not valid(h,ag.ticket)
    assert sum(x["kind"]=="candidate" and x["source"]=="plan" for x in ag.trace) == 1
    h = append(h,disclose,"Yes.")
    assert ag.run(h,lambda:6) == b and ag.ticket is None
    assert len(calls) == 1


@pytest.mark.parametrize("arm",["v34","freeze34"])
def test_selection_then_customer_revises(arm):
    ag,h,a,b,calls = setup(arm)
    h = append(h,ag.run(h,lambda:10),GIFT)
    h = append(h,ag.run(h,lambda:9),"Yes, but use "+CARD+" instead.")
    msg = ag.run(h,lambda:7)
    if arm == "freeze34":
        assert ag.paused and msg["name"] not in WRITES and not ag.ticket
    else:
        assert ag.trace[-1]["kind"] == "redisclose" and CARD in str(msg)
        assert ag.run(append(h,msg,"Yes."),lambda:5) == a


@pytest.mark.parametrize("reply",["Yes.","No","Never mind","Option 1 ###STOP###","2, but not now"])
def test_choice_does_not_authorize(reply):
    ag,h,a,b,calls = setup()
    h = append(h,ag.run(h,lambda:10),reply)
    assert ag.run(h,lambda:9)["name"] not in WRITES
    assert sum(x["kind"]=="conflict" for x in ag.trace) == 1


def test_same_pool_controls_and_no_primary_leakage():
    calls, pools = [], []
    for arm in ("v34","pick34","same34"):
        ag,h,a,b,c = setup(arm)
        ag.actor = lambda h,left: say("draft_private_test_marker")
        ag.run(h,lambda:10)
        p, = [x for x in ag.trace if x["kind"]=="panel"]
        pools.append(p["pool"])
        assert bool(ag.pending_choice) == (arm!="pick34")
        assert "draft_private_test_marker" not in c[0][2]
        calls.append(c[0][1])
    assert pools[0]==pools[1]==pools[2] and calls==[M,M,Q]


def test_late_no_extra_and_nonadjacent_deny():
    ag,h,a,b,c = setup()
    assert ag.run(h,lambda:3)["name"] == "respond" and not c and not ag.pending_choice
    ag,h,a,b,c = setup()
    h = append(h,ag.run(h,lambda:9),GIFT)
    assert ag.run(append(h,say("Okay?"),"Yes."),lambda:8)["name"] not in WRITES
    assert ag.paused
    assert not allowed(h[:1],a)
    assert not allowed(h+[("customer","cancel this")],dict(a,kwargs=dict(a["kwargs"],order_id="#W9")))


def test_limit_new_model_calls():
    ag,h,a,b,c = setup("models34")
    ag.actor = lambda h,left: say("More?")
    b["kwargs"]["item_ids"] = ["999"]
    for _ in range(4):
        msg = ag.run(h,lambda:15)
        h = append(h,msg,"Please check.")
    assert len(c) == 2 and all(v[0]=="propose" for v in c)
