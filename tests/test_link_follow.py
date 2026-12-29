import json
import pytest
from dav.intent_probe import prefix
from dav.link_follow import remaining
from dav.open_intake import ASK_LOGIN
from dav.op_policy import WRITES,say
from dav.tx_policy import build


def test_follow_sample_is_unique_and_blind():
    pool=[dict(index=i,id=str(i),group=str(i%3),kind="cancel",several=True) for i in range(9)]
    rows=remaining(pool,{"0"})
    assert rows==remaining(pool[::-1],{"0"})
    assert {t["group"] for t in rows}=={"1","2"} and len(rows)==2
    assert all(set(t)=={"index","id","group"} for t in rows)


def test_first_question_is_not_permission():
    h=[("customer","I want to cancel my order.")]
    for arm in ("v40","late40","long40","freeze40"):
        a=build(arm,[],"",None)
        q=a.run(h,lambda:15.)
        assert q["name"]=="respond" and not a.ticket
        assert (q==say(ASK_LOGIN))==(arm=="late40")
        assert "reason" in q["kwargs"]["content"] or arm=="late40"


@pytest.mark.parametrize("arm",["v40","late40","long40","freeze40"])
def test_binding_includes_approval(arm):
    h=prefix()
    h[0]=("customer","Cancel the order by mistake. I don't remember the order number.")
    o=json.loads(h[-1][1])
    o["status"]="pending"
    h[-1]=("tool",json.dumps(o))
    a=build(arm,[],"",None)
    q=a.run(h,lambda:15.)
    assert q["name"]=="respond" and a.ticket
    assert a.ticket["form"]==("dispatch" if arm=="long40" else "brief")
    h.extend([("agent",q),("customer","Yes. ###STOP###")])
    assert a.run(h,lambda:12.)["name"] not in WRITES and a.ticket is None


def test_no_extra_login_when_available():
    a=build("v40",[],"",None)
    q=a.run([("customer","I want to return something. me@example.org")],lambda:15.)
    assert q["name"]=="find_user_id_by_email" and not a.ticket
