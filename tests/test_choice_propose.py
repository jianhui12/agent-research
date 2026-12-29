"""最小分离提问与许可时序的合成样例。"""
from itertools import combinations, product
import json
import pytest

from dav.choice_propose import cover, reduced, new_return
from dav.intent_probe import prefix, draft
from dav.intent_scope import ticket, valid
from dav.op_policy import WRITES
from dav.tx_policy import build


def test_pair_cover_minimal_and_order_invariant():
    cols=[[0,1,0,1],[0,1,0,1],[1,1,2,2],[1,1,1,1]]
    assert cover(cols)==(0,2)
    assert cover([c[::-1] for c in cols])==(0,2)
    assert not cover(cols[:2])
    assert not cover([[0],[1]]) and not cover(cols*4)
    for n in range(2,7):
        rows=list(product(range(2),repeat=3))[:n]
        cols=list(zip(*rows))
        best=cover(cols)
        def distinct(subset):
            return len(set(tuple(x[i] for i in subset) for x in rows))==n
        assert distinct(best)
        for k in range(len(best)):
            assert not any(distinct(sub) for sub in combinations(range(3),k))


def test_compact_questions_require_real_distinct_projections():
    qs=[dict(kind="field",fields=1,groups=g,
             prompt=f"For the Shirt, what {k} should the replacement have? Include other requests.")
        for k,g in zip(["color","shade","size"],[[1,1,2,2],[1,1,2,2],[0,1,0,1]])]
    x=reduced(qs)
    assert x["fields"]==2 and len(set(x["groups"]))==4
    assert "size" in x["prompt"] and "shade" not in x["prompt"]
    assert not reduced(qs[:2]) and not reduced(qs[1:])


@pytest.mark.parametrize("arm",["v46","short46","freeze46","fixed46"])
def test_exact_order_return_needs_an_adjacent_complete_grant(arm):
    h=prefix()
    p=build(arm,[],"",None)
    a=p.run(h,lambda:15.)
    t=p.ticket
    answer="Yes, I authorize the return on order #W1 for the Shirt (101) with a refund to credit_card_1111. Thank you!"
    assert t and "Shirt (101)" in a["kwargs"]["content"]
    for bad in (answer+" I might change my mind.",answer.replace("101","102"),
                answer.replace("W1","W9"),answer+" ###STOP###"):
        assert not valid(h+[("agent",a),("customer",bad)],t)
    h.extend([("agent",a),("customer",answer)])
    assert valid(h,t)==(arm!="short46")
    assert (p.run(h,lambda:8.)["name"] in WRITES)==(arm!="short46")


def test_entire_replacement_scope_requires_a_new_grant():
    h=prefix()
    old=draft(h)
    t=ticket(h,old)
    def updated(s):
        return new_return(h+[("agent",t["ask"]),("customer",s)],t)
    text="I have a correction: update the return to cover only the Shirt and Pants."
    assert updated(text)["kwargs"]["item_ids"]==["101","102"]
    assert not updated(text+" Not sure yet.")
    assert not updated(text.replace("Pants","Gloves"))
    assert not updated("What about the pants?")
    p=build("v46",[],"",None)
    ask=p.run(h,lambda:16.)
    previous=p.ticket
    h.extend([("agent",ask),("customer",text)])
    issue=p.run(h,lambda:12.)
    assert issue["name"] not in WRITES and p.ticket
    assert not valid(h,previous)
    h.extend([("agent",issue),("customer","Yes.")])
    assert not valid(h,previous) and valid(h,p.ticket)
    assert p.run(h,lambda:6.)["kwargs"]["item_ids"]==["101","102"]


def test_cancel_service_withdrawal_is_not_a_new_reason():
    h=prefix()
    h[0]="customer","Cancel order #W1 by mistake."
    h[-1]="tool",json.dumps(dict(json.loads(h[-1][1]),status="pending"))
    p=build("v46",[],"",None)
    a=p.run(h,lambda:16.)
    assert p.ticket
    h.extend([("agent",a),("customer","I no longer need the order cancelled.")])
    assert p.run(h,lambda:12.)["name"] not in WRITES
    assert not p.ticket and p.paused
