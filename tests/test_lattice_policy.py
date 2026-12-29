import json
from itertools import product

import pytest

from dav.lattice_bind import bind, payment, restricted, split_rows
from dav.lattice_policy import Lattice, assemble, decide, factors, top
from dav.op_policy import action, say
from dav.open_space import CHANGE


def fixture():
    items=[dict(name=name,item_id=str(j+100),product_id=str(j+200),price=10,
                options=dict(color="black",size="small")) for j,name in enumerate(["Mug","Hat","Jacket"])]
    cats={j:{str(300+10*j+k):dict(options=dict(color=color,size=size),available=True,price=11)
             for k,(color,size) in enumerate(product(["blue","red"],["large","small"]))} for j in range(3)}
    return items,cats


PAY=" Please use the original payment method for any price difference."
FULL="I need to change two items. For the Mug, I want blue, large. For the Hat, red, small."


def history(s=FULL+PAY):
    items,cats=fixture()
    h=[("customer",s)]
    def add(a,r):
        h.extend([("agent",a),("tool",json.dumps(r) if not isinstance(r,str) else r)])
    add(action("find_user_id_by_email",email="test@example.com"),"user1")
    add(action("get_user_details",user_id="user1"),
        dict(user_id="user1",orders=["#W123"],payment_methods={"credit_card_1":dict(source="credit_card")}))
    add(action("get_order_details",order_id="#W123"),
        dict(user_id="user1",order_id="#W123",items=items,status="pending",
             payment_history=[dict(transaction_type="payment",payment_method_id="credit_card_1",amount=30)]))
    for j in (0,1):
        add(action("get_product_details",product_id=items[j]["product_id"]),
            dict(product_id=items[j]["product_id"],variants=cats[j]))
    return h


def test_heap_exact_against_exhaustive():
    c=[[0,1,4],[0,2,2],[1,3,5,7]]
    d=[list(range(len(row))) for row in c]
    oracle=sorted(product(*d),key=lambda z:sum(a[i] for a,i in zip(c,z)))
    assert list(top(d,c,15))==list(map(list,oracle[:15]))
    assert not list(top([[]],[[]]))


def test_factor_binding_and_open_items():
    items,cats=fixture()
    rows=[(0,"change the mug and hat"),(2,"for the hat, small and red."),(4,"blue large mug")]
    selected,parts=split_rows(rows,items)
    assert selected==[0,1]
    state,doubt=bind(items,selected,cats,parts)
    assert state[1]==dict(color=("red",2),size=("small",2))
    assert factors(items,selected,cats,state,doubt)[0]==[["300"],["313"]]
    assert not bind(items,selected,cats,parts,True)[0][1]
    extended=split_rows(rows+[(6,"also change the jacket")],items)[0]
    assert extended==[0,1,2]


def test_ambiguous_shared_value_does_not_attach():
    items,cats=fixture()
    _,doubt=bind(items,[0,1],cats,[(1,None,"red")])
    assert all(doubt.values())


def test_conflict_then_revision():
    items,cats=fixture()
    parts=[(1,1,"red"),(2,1,"blue")]
    assert bind(items,[1],cats,parts)[1][1]=={"color"}
    assert bind(items,[1],cats,parts,after=1)[0][1]["color"]==("blue",2)


@pytest.mark.parametrize("bad",["only if available","don't change it","use #W124","under $30","except the mug"])
def test_limits(bad):
    assert restricted([bad],"#W123")


def test_order_ownership_and_payment():
    assert assemble(history(),"#W876",None,None,False) is None
    h=history(FULL)
    z=assemble(h,"#W123",None,None,False)
    assert z["pay"] and decide(z,4,set(),True,False)[0]=="ask"
    assert decide(z,3,set(),True,False)[0]=="stop"
    assert decide(z,5,set(),False,False)[0]=="stop"
    s=assemble(history(FULL+" Use the payment method from that purchase."),"#W123",None,None,False)
    assert s["choices"][0]["kwargs"]["payment_method_id"]=="credit_card_1"
    assert not s["pay"]


def test_read_only_the_requested_catalogs():
    h=history()[:-2]
    assert assemble(h,"#W123",None,None,False)["read"]==action("get_product_details",product_id="201")
    assert assemble(history(),"#W123",None,None,False)["choices"][0]["kwargs"]["new_item_ids"]==["300","313"]


def test_clarification_needed_and_never_authorizes():
    h=history("Please change the Mug and Hat."+PAY)
    z=assemble(h,"#W123",None,None,False)
    assert z["scope"]["width"]==16
    assert len(z["choices"])==12
    assert decide(z,5,set(),True,False)[0]=="ask"
    assert decide(z,3,set(),True,False)[0]=="stop"
    assert decide(z,5,set(),False,False)[0]=="stop"


@pytest.mark.parametrize("arm",["v47","freeze47"])
def test_reauthorization_changes_one_product_only(arm):
    h=history()
    p=Lattice(arm,[],"",None)
    ask=p.run(h,lambda:30.)
    assert p.ticket and ask==p.ticket["ask"]
    h.extend([("agent",ask),("customer","I have a correction. For the Hat, I want blue instead of red.")])
    ask2=p.run(h,lambda:29.)
    if arm=="freeze47":
        assert not p.ticket and p.paused
        return
    assert p.ticket and ask2!=ask and p.ticket["action"]["kwargs"]["new_item_ids"]==["300","311"]
    h.extend([("agent",ask2),("customer","Yes.")])
    assert p.run(h,lambda:28.)["kwargs"]["new_item_ids"]==["300","311"]


def test_stop_cancels_even_on_yes():
    h=history()
    p=Lattice("v47",[],"",None)
    q=p.run(h,lambda:30.)
    assert p.ticket
    h.extend([("agent",q),("customer","Yes. ###STOP###")])
    assert p.run(h,lambda:30.)["name"]=="respond"
    assert not p.ticket


def test_scope_tail_and_retraction():
    items,cats=fixture()
    sel,parts=split_rows([(1,"for the mug from my recent order, make it blue, if possible.")],items)
    state,doubt=bind(items,sel,cats,parts)
    assert state[0]["color"]==("blue",1) and not doubt[0]
    assert restricted(["please stop.","i want the mug"],"#W123")
    assert bind(items,[0],cats,[(1,None,"i need lavender"),(3,0,"large")])[1][0]
    st,doubt=bind(items,[0],cats,[(1,0,"blue"),(1,None,"everything else remains the same")])
    assert st[0]["color"]==("blue",1) and st[0]["size"]==("small",1)
    assert not doubt[0]


def test_one_omission_reduces_redundant_fields():
    from dav.lattice_review import select_fields
    z=dict(names=["A","B"],scope=dict(support=[{},{}],conflicts=0),
           needs=[("A",["x","y","z"]),("B",["u","v","w"])],
           tables=[[dict(x=k,y=k,z="0") for k in "01"],[dict(u=k,v=k,w="1") for k in "01"]])
    compact=select_fields(z,5,False)
    assert compact["worst"]==1 and compact["complete"]==1
    assert compact["asked"]==4 and compact["total"]==6
    assert select_fields(z,5,True)["asked"]==6
    z["scope"]["conflicts"]=1
    assert select_fields(z,5,True) is None


def test_open_range_must_be_confirmed_before_proposing():
    from dav.lattice_review import Review
    h=history("I want to change the Mug to blue, large."+PAY)[:-2]
    p=Review("v48",[],"",None)
    q=p.run(h,lambda:29.)
    assert not p.ticket and "What else" in q["kwargs"]["content"]
    h.extend([("agent",q),("customer","Only the Mug.")])
    q2=p.run(h,lambda:28.)
    assert p.ticket and p.ticket["ask"]==q2 and len(p.ticket["action"]["kwargs"]["item_ids"])==1


def test_new_item_creates_read_and_new_scope():
    from dav.lattice_review import Review
    h=history("I want to change the Mug to blue, large."+PAY)[:-2]
    p=Review("v48",[],"",None)
    q=p.run(h,lambda:29.)
    h.extend([("agent",q),("customer","Please also change the Hat to red, small.")])
    assert p.run(h,lambda:28.)==history()[-2][1] and not p.ticket
    h+=history()[-2:]
    assert p.run(h,lambda:27.)["name"]=="respond" and p.ticket
    assert p.ticket["action"]["kwargs"]["new_item_ids"]==["300","313"]


def test_ticket_after_correction_requires_fresh_approval():
    from dav.lattice_review import Review
    h=history()
    p=Review("v48",[],"",None)
    q=p.run(h,lambda:30.)
    assert p.ticket
    h.extend([("agent",q),("customer","Wait, I have a correction. For the Hat, blue, not red.")])
    second=p.run(h,lambda:28.)
    assert p.ticket and second!=q and p.ticket["action"]["kwargs"]["new_item_ids"]==["300","311"]
    h.extend([("agent",second),("customer","No")])
    assert p.run(h,lambda:27.)["name"]=="respond" and not p.ticket


def test_charge_suffix_and_conditional_hold():
    from dav.lattice_review import Review
    p=Review("v48",[],"",None)
    h=history(FULL[:-1]+" I'd like to use the same payment method from the original purchase.")
    assert p.run(h,lambda:30.)["name"]=="respond" and p.ticket
    p=Review("v48",[],"",None)
    assert p.run(history(FULL+PAY+" Only if it is under $100."),lambda:29.)["name"]=="respond"
    assert not p.ticket


def test_joint_minimax_center_matches_cartesian_domain():
    from dav.lattice_draft import center
    tables=[
        [dict(a=x,b=y) for x,y in [("a","b"),("a","c"),("d","c")]],
        [dict(z=x) for x in "xy"]]
    pair=list(product(*tables))
    def dist(a,b):
        return sum(v!=y[k] for x,y in zip(a,b) for k,v in x.items())
    optimum=min(max(dist(a,b) for b in pair) for a in pair)
    assert sum(center(x)[0] for x in tables)==optimum==2
    assert center(tables[0])[2]==1
    with pytest.raises(ValueError):
        center([{"x":"a"},{"y":"b"}])


def test_draft_answer_yes_has_no_authority():
    from dav.lattice_draft import Draft
    h=history("I want to change the Mug to blue and the Hat to red."+PAY)
    p=Draft("v49",[],"",None)
    q=p.run(h,lambda:30.)
    assert "working draft" in q["kwargs"]["content"] and p.ticket is None
    h.extend([("agent",q),("customer","Yes.")])
    assert p.run(h,lambda:29.)["name"]=="respond"
    assert not p.ticket and p.paused


def test_draft_response_updates_public_preferences_before_approval():
    from dav.lattice_draft import Draft
    h=history("I want to change the Mug to blue and the Hat to red."+PAY)
    p=Draft("v49",[],"",None)
    q=p.run(h,lambda:30.)
    h.extend([("agent",q),("customer","Mug: blue, large. Hat: red, small.")])
    proposal=p.run(h,lambda:29.)
    assert p.ticket and p.ticket["form"]=="proof_close_offer"
    for phrase in ("300","313","blue","red","2.00","credit_card_1","only be made once"):
        assert phrase in proposal["kwargs"]["content"]
    h.extend([("agent",proposal),("customer","Yes, please proceed.")])
    assert p.run(h,lambda:28.)["kwargs"]["new_item_ids"]==["300","313"]


def test_final_approval_cannot_survive_stop_or_revision():
    from dav.lattice_draft import Draft
    from dav.intent_scope import valid
    for arm in ("v49","direct49","freeze49"):
        p=Draft(arm,[],"",None)
        h=history()
        ask=p.run(h,lambda:30.)
        initial=p.ticket
        assert initial and initial["ask"]==ask
        for text in ("Yes, please proceed. ###STOP###","Yes, but not the Hat.","No."):
            assert not valid(h+[("agent",ask),("customer",text)],initial)
        h.extend([("agent",ask),("customer","I have a correction. For the Hat, blue instead of red.")])
        q=p.run(h,lambda:29.)
        assert q["name"]=="respond"
        if arm=="freeze49":
            assert p.ticket is None
        else:
            assert p.ticket["form"]=="proof_close_renew"
            assert p.ticket["action"]["kwargs"]["new_item_ids"]==["300","311"]
            assert "previous proposal is void" in q["kwargs"]["content"]
