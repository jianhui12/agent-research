from dav.tau_policy import Calibration, make_policy, observe


def test_mechanism_154():
    r=dict(id="task",domain="retail",v=[0,0],k=2,group="x",
           x=[dict(kind="gate",name="return_delivered_order_items",op=0,n=2,size=420),
              dict(kind="arg",name="return_delivered_order_items",op=0,n=2,size=780)],
           scores={u:dict(cost=.02,y=int(u=="1,1")) for u in ["0,0","0,1","1,0","1,1"]},
           reviews={"other":[dict(value=1,cost=.4),dict(value=1,cost=.3)],
                    "same":[dict(value=0,cost=.3),dict(value=0,cost=.3)]})
    o=observe(r)
    c=Calibration([r])
    p=make_policy(c,"v154",o)
    assert type(p).__name__=="V154"
    assert p.net(0)==0
    r["scores"]["1,0"]["y"]=1
    assert p.net(0)>0 and p.commit(0,1)==[1,0]
