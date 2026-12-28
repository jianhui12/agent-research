from copy import deepcopy
import json
import pytest

from dav.conflict_profile import matched
from dav.conflict_choice import question,select
from dav.conflict_preference import Preference, recover
from dav.intent_scope import ticket
from dav.intent_probe import prefix,CARD
from dav.op_policy import action,WRITES


def fixture():
    h = prefix()
    h[0] = ("customer","I would like to exchange my shirt on order #W1.")
    u = json.loads(h[4][1])
    u.pop("user_id")
    h[4] = ("tool",json.dumps(u))
    o = json.loads(h[-1][1])
    o["items"] = [dict(o["items"][0],item_id="100",options=dict(size="small",color="black",material="cotton"))]
    o["payment_history"][0]["amount"] = 20.
    h[-1] = ("tool",json.dumps(o))
    variants = {}
    for i,(color,size) in enumerate([("blue","small"), ("red","small"), ("blue","medium"),
            ("red","medium"),("green","medium"),("green","large"),("green","medium"),("green","small")],1):
        options = dict(color=color,size=size,material="wool" if i==7 else "cotton")
        variants[str(100+i)] = dict(options=options,available=i!=8,price=20.+i)
    h += [("agent",action("get_product_details",product_id="501")),
          ("tool",json.dumps(dict(product_id="501",variants=variants)))]
    pool = [action("exchange_delivered_order_items",order_id="#W1",item_ids=["100"],
                   new_item_ids=[k],payment_method_id=CARD) for k in ("101","102")]
    q = question(h,pool,matched)
    return h,dict(q,index=len(h))


def attempt(reply):
    h,q = fixture()
    h += [("agent",q["ask"]),("customer",reply)]
    prior = select(q,reply)
    a,decision = recover(h,q)
    ag = Preference("v34",[], "",None)
    ag.pending_choice = q
    ag.queried = True
    ask = ag.run(h,lambda:10)
    assert ask["name"] not in WRITES
    if a:
        t = ticket(h,a,"brief")
        assert ag.ticket == t and t["ask"] == ask
        yes = h+[("agent",ask),("customer","Yes.")]
        assert ag.run(yes,lambda:8)==a
    else:
        assert ag.ticket is None
    return [(x["kwargs"]["new_item_ids"][0] if x else None) for x in (prior,a)],decision


def test_rebuild_check_price_and_stop():
    h,q=fixture()
    h += [("agent",q["ask"]),("customer","Green large cotton.")]
    a,kind = recover(h,q)
    assert a["kwargs"]["new_item_ids"] == ["106"] and kind == "fresh_sku"
    assert a["kwargs"]["payment_method_id"] == CARD
    agent=Preference("v34",[], "",None)
    agent.pending_choice=q
    msg=agent.run(h,lambda:12)
    assert "USD 6.00" in str(msg)
    assert agent.run(h+[("agent",msg),("customer","Yes. ###STOP###")],lambda:7)["name"] not in WRITES
    bad=deepcopy(q)
    bad["choices"][0]["action"]["kwargs"]["new_item_ids"]=["107"]
    assert recover(h,bad)[0] is None
    assert recover(h[:-2],q)[0] is None


@pytest.mark.parametrize("s",["green medium","red and blue", "108","I'll pay with another card",
                              "Yes, go ahead","red large","option 1 if free","Stop!"])
def test_no_unique_new_decision(s):
    assert attempt(s)[0][1] is None


@pytest.mark.parametrize("verb",["ship it to my office", "send it to my neighbor",
                                  "change the recipient", "reroute this package",
                                  "schedule delivery tomorrow"])
def test_do_not_ignore_other_effects(verb):
    assert attempt("Medium cotton in red, and "+verb)[0][1] is None
