import json
from dataclasses import replace
from dav.recur_cases import cases,N
from dav.recur_replay import window,mask,ARMS,STRESS


def fake(data,order_id,item_ids,new_item_ids,payment_method_id):
    order=data["orders"][order_id]
    order["new"]=new_item_ids
    return json.dumps(order)


def perfect():
    items=list(cases("test"))[:N]
    rows=[[c.miss,c.first,c.mid,c.final^(c.bad<<c.field),
           2*c.field+(((c.final>>c.field)&1)^c.bad),0,1] for c in items]
    return items,rows


def test_no_truth_outside_gate():
    items,rows=perfect()
    for a in ARMS+STRESS:
        r=window(fake,items,rows,a,0)
        assert sum(r[:3])==48
        if a in ("all","none","whole","expired"):
            assert r[3]==48*(a=="all")
        elif a not in STRESS:
            assert r[3]==24
        if a!="expired":
            assert r[1]<=r[4]
    assert window(fake,items,rows,"blind_all",0)[1]==16
    assert window(fake,items,rows,"expired",0)[2]==48
    assert window(fake,items,rows,"all",0)[0]==48


def test_unpurchased():
    items,rows=perfect()
    for a in ARMS+STRESS:
        take,_=mask(a,items,rows,0)
        other=[replace(c,bad=1-c.bad,final=c.final^(1<<c.field)) if not b else c
               for c,b in zip(items,take)]
        assert mask(a,other,rows,0)[0]==take


def test_commit_fails_without_intent():
    items,rows=perfect()
    for r in rows:
        r[2]=-1
    for a in ARMS+STRESS:
        assert window(fake,items,rows,a,0)[:3]==[0,0,48]
