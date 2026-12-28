from copy import deepcopy
import json
import pytest
from dav.conflict_profile import matched
from dav.intent_probe import prefix
from dav.intent_scope import ticket
from dav.op_policy import action, WRITES
from dav.tx_policy import build


def fixture():
    h = prefix()
    profile = json.loads(h[4][1])
    profile.pop("user_id")
    h[4] = ("tool",json.dumps(profile))
    return h


def test_link_does_not_mutate_or_rewrite_history():
    h = fixture()
    orig = deepcopy(h)
    assert matched(h)[1]["user_id"] == "test_user"
    assert h == orig and "user_id" not in json.loads(h[4][1])
    assert matched(prefix())[1] == matched(h)[1]


@pytest.mark.parametrize("case",["wrong_id","wrong_request","foreign","early","another_user","error"])
def test_profile_must_be_bound(case):
    h = fixture()
    if case == "wrong_id":
        h[4] = ("tool", json.dumps(dict(json.loads(h[4][1]),user_id="other")))
    elif case == "wrong_request":
        h[3][1]["kwargs"]["user_id"] = "other"
    elif case == "foreign":
        h[4] = ("tool", json.dumps(dict(json.loads(h[4][1]),orders=["#W2"])))
    elif case == "early":
        h = h[:1]+h[3:5]+h[1:3]+h[5:]
    elif case == "error":
        h += [h[3],("tool","Error: user not found")]
    else:
        h += [h[1],("tool","someone_else")]
    assert not matched(h)[1]


def test_real_schema_now_reaches_secondary_and_requires_approval():
    h = fixture()
    h[0] = ("customer","Cancel order #W1.")
    h[-1] = ("tool",json.dumps(dict(json.loads(h[-1][1]),status="pending")))
    a = action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    b = dict(a,kwargs=dict(a["kwargs"],reason="no longer needed"))
    def agent(label):
        ag = build(label, [], "", lambda *args: json.dumps(b))
        ag.names.add(a["name"])
        ag.actor = lambda h,left: a
        return ag
    old, new = agent("v34"), agent("v35")
    old.run(h,lambda:10)
    assert not old.extra
    q = new.run(h,lambda:10)
    assert new.extra == 1 and new.pending_choice and not new.ticket
    h += [("agent",q),("customer","no longer needed")]
    d = new.run(h,lambda:8)
    assert new.ticket and new.ticket == ticket(h,b,"brief") and d["name"] not in WRITES
    assert new.run(h+[("agent",d),("customer","Yes.")],lambda:7)==b
