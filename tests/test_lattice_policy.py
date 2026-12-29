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
