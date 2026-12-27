from dav.tau_policy import Calibration, make_policy, observe


def test_mechanism_170():
    r=dict(id="task",domain="retail",v=[0,0],k=2,group="x",
           x=[dict(kind="gate",name="return_delivered_order_items",op=0,n=2,size=420),
              dict(kind="arg",name="return_delivered_order_items",op=0,n=2,size=780)],
           scores={u:dict(cost=.02,y=int(u=="1,1")) for u in ["0,0","0,1","1,0","1,1"]},
           reviews={"other":[dict(value=1,cost=.4),dict(value=1,cost=.3)],
                    "same":[dict(value=0,cost=.3),dict(value=0,cost=.3)]})
    o=observe(r)
    c=Calibration([r])
    p=make_policy(c,"v170",o)
    assert type(p).__name__=="V170"
    o["scope"]={1:[[True,False],[True,True]]}
    p.keep=lambda j:True
    assert p.query(1)[0]==0
    assert p.query(.4) is None
