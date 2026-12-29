"""可兑现动作、改案、同案重询和原样授权的公开历史测试。"""
from copy import deepcopy
import json
import pytest

from dav.choice_frontier import decide
from dav.choice_context import charge_gap, restatement
from dav.choice_revision import reask, amend
from dav.intent_probe import prefix, CARD, draft
from dav.intent_scope import ticket, valid
from dav.op_policy import action, WRITES, say
from dav.tx_policy import build


ARMS = ["fixed45","once45","freeze45","v45"]


def cancel():
    h=prefix()
    h[0]="customer","Cancel order #W1 by mistake."
    h[-1]="tool",json.dumps(dict(json.loads(h[-1][1]),status="pending"))
    return h


def test_deadline_and_uncertainty():
    check=[dict(kind="check",fields=1,groups=[0])]
    assert decide(1,check,2,10,stage="ready")["action"]=="pause"
    assert decide(1,check,3,10,stage="ready")["action"]=="fast"
    assert decide(1,check,4,3,stage="ready",uncertain=True)["action"]!="check"
    assert decide(1,check,7,12,stage="ready",uncertain=True)["action"]=="check"
    assert decide(1,check,7,12,stage="ready",verbose=True)["action"]=="fast"
    assert decide(1,check,7,12,stage="ready",fixed=True,verbose=True)["action"]=="offer"
    assert decide(1,check,7,12,stage="blocked")["action"]=="pause"
    assert decide(1,check,7,12,stage="retry")["action"]=="retry"
    assert decide(1,check,7,12,stage="renew")["action"]=="renew"
    for b in range(0,10):
        for t in (.1,1.9,2.,3.,3.99,4.,10.):
            result=decide(1,check,b,t,stage="ready",uncertain=True)
            if t<2 or b<3:
                assert result["action"]=="pause"
            if t<4 or b<4:
                assert result["action"]!="check"
    for n in (0,2,64,65):
        with pytest.raises(ValueError):
            decide(n,[],5,12,stage="renew")


def test_suffix_values_require_an_extra_slot():
    for b in (3,4,6):
        yes,no=(decide(1,[],b,12,stage="ready",retry=x) for x in (True,False))
        assert (yes["score"]>no["score"])==(b>=4)
    a,b,c=[dict(kind=k,fields=i,groups=v) for k,i,v in (
        ("field",1,[0,0,1,1]),("field",1,[0,1,0,1]),("joint",2,[0,1,2,3]))]
    assert decide(4,[a,b],4,10)["action"]=="pause"
    assert decide(4,[a,b,c],4,10)["action"]=="joint"
    assert decide(4,[a,b,c],4,10,fixed=True)["action"]=="field"


@pytest.mark.parametrize("arm",ARMS)
@pytest.mark.parametrize("answer,ok",[
    ("Yes.",True),("Yes, please submit the return.",True),("Yes if free.",False),
    ("No.",False),("###STOP###",False),("Yes ###STOP###",False),("Sure.",False)])
def test_grant_boundary_identical(arm,answer,ok):
    h=prefix()
    p=build(arm,[],"",None)
    p.audit_candidates=True
    msg=p.run(h,lambda:16.)
    t=deepcopy(p.ticket)
    assert t and ticket(h,t["action"],t["form"])==t
    assert all(k in msg["kwargs"]["content"] for k in ("#W1",CARD,"USD 20.00","Shirt"))
    h.extend([("agent",msg),("customer",answer)])
    assert valid(h,t)==ok
    assert (p.run(h,lambda:10.)["name"] in WRITES)==ok


@pytest.mark.parametrize("arm",ARMS)
def test_retry_invalidates_every_old_grant(arm):
    h=cancel()
    p=build(arm,[],"",None)
    ask=p.run(h,lambda:15.)
    t=deepcopy(p.ticket)
    h.extend([("agent",ask),("customer","Yes, please cancel order #W1.")])
    assert not valid(h,t)
    again=p.run(h,lambda:12.)
    assert again["name"] not in WRITES
    if arm in ("once45","freeze45"):
        assert p.paused and not p.ticket
        return
    assert p.ticket and p.ticket["form"]=="review_retry"
    assert p.ticket["action"]==t["action"] and p.ticket["index"]!=t["index"]
    h.extend([("agent",again),("customer","Yes.")])
    assert not valid(h,t) and valid(h,p.ticket)
    assert p.run(h,lambda:10.)==t["action"]


def test_retry_only_once_and_never_on_a_condition():
    h=cancel()
    p=build("v45",[],"",None)
    a=p.run(h,lambda:15.)
    t=p.ticket
    fmt="Yes, I would like to cancel order #W1 and receive a refund of USD 50.00 to credit_card_1111."
    for answer in ("No","Stop","Okay if free","###STOP###","Sure, except the shirt",
                  "Yes, please cancel order #W2.",fmt.replace("50","51"),fmt.replace("1111","2222"),
                  fmt+" Actually please wait."):
        assert not reask(h+[("agent",a),("customer",answer)],t,t["action"])
    h.extend([("agent",a),("customer",fmt)])
    assert reask(h,t,t["action"])
    second=p.run(h,lambda:12.)
    assert p.repeated and p.ticket
    h.extend([("agent",second),("customer","Okay.")])
    assert p.run(h,lambda:10.)["name"] not in WRITES and not p.ticket and p.paused
    assert len([x for x in p.trace if x["kind"]=="redisclose"])==1


@pytest.mark.parametrize("arm",ARMS)
def test_changed_reason_must_be_separately_authorized(arm):
    h=cancel()
    p=build(arm,[],"",None)
    ask=p.run(h,lambda:15.)
    t=p.ticket
    h.extend([("agent",ask),("customer","Actually the reason is that I no longer need it.")])
    revised=p.run(h,lambda:12.)
    if arm=="freeze45":
        assert p.paused and not p.ticket
        return
    assert p.ticket and p.ticket["form"]=="review_renew" and not p.repeated
    h.extend([("agent",revised),("customer","Yes.")])
    assert not valid(h,t) and valid(h,p.ticket)
    assert p.run(h,lambda:8.)["kwargs"]["reason"]=="no longer needed"


def test_subset_return_and_no_other_instructions():
    h=prefix()
    a=draft(h)
    a["kwargs"]["item_ids"]=["101","102"]
    t=ticket(h,a)
    def update(s):
        return amend(h+[("agent",t["ask"]),("customer",s)],t)
    assert update("Actually, I only want to return the Shirt.")["kwargs"]["item_ids"]==["101"]
    assert not update("Actually, I only want to return the Shirt if free.")
    assert not update("Please only return the shirt and change my address.")
    assert not update("Actually, I only want to return the Shirt. ###STOP###")


def test_amend_only_one_visible_attribute_and_keep_other_units():
    h=prefix()
    order=json.loads(h[-1][1])
    order["items"][0]["options"]=dict(color="white",size="L")
    h[-1]="tool",json.dumps(order)
    variants={k:dict(available=True,options=dict(color=c,size=s),price=25.)
              for k,c,s in (("201","blue","L"),("301","red","L"),("401","red","XL"))}
    h.extend([("agent",action("get_product_details",product_id="501")),
              ("tool",json.dumps(dict(product_id="501",variants=variants)))])
    a=action("exchange_delivered_order_items",order_id="#W1",item_ids=["101"],
             new_item_ids=["201"],payment_method_id=CARD)
    t=ticket(h,a)
    def update(s):
        return amend(h+[("agent",t["ask"]),("customer",s)],t)
    text='Actually, I want to change the color of the Shirt to be "red" instead of "blue". Everything else remains the same.'
    assert update(text)["kwargs"]["new_item_ids"]==["301"]
    assert not update(text.replace("blue","yellow"))
    assert not update(text.replace("Shirt","Pants"))
    assert not update(text+" Unless it costs extra.")
    assert not charge_gap(h,a)
    h[0]="customer","Please exchange my shirt. The other item uses an SD card."
    assert charge_gap(h,a)


def test_soft_prompt_does_not_repeat_on_refusal_or_mixed_identity():
    h=prefix()
    state=dict(oid="#W1",operation=None)
    assert restatement(h,"#W1",state)
    for text in ("Do not submit.","No, thanks.","Stop now.","Use order #W2.","Yes ###STOP###"):
        assert not restatement(h+[("agent",say("Details?")),("customer",text)],"#W1",state)
