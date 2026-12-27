from dav.tau_policy import Calibration, make_policy, observe


def test_mechanism_162():
    r=dict(id="task",domain="retail",v=[0,0],k=2,group="x",
           x=[dict(kind="gate",name="return_delivered_order_items",op=0,n=2,size=420),
              dict(kind="arg",name="return_delivered_order_items",op=0,n=2,size=780)],
           scores={u:dict(cost=.02,y=int(u=="1,1")) for u in ["0,0","0,1","1,0","1,1"]},
           reviews={"other":[dict(value=1,cost=.4),dict(value=1,cost=.3)],
                    "same":[dict(value=0,cost=.3),dict(value=0,cost=.3)]})
    o=observe(r)
    c=Calibration([r])
    p=make_policy(c,"v162",o)
    assert type(p).__name__=="V162"
    r["reviews"]["qwen"]=[dict(value=1,cost=.2),dict(value=0,cost=.3)]
    r["scores"]["1,0"]["y"]=1
    r["reviews"]["other"][0]["value"]=0
    p=make_policy(Calibration([r]),"v162",o)
    assert p.query(1)==(0,"qwen")
    assert p.commit(0,1)==[1,0]
    assert make_policy(c,"mistral",o).query(.6)[1]=="mistral"
