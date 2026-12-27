import runpy
from pathlib import Path
from dataclasses import replace
from dav.goal_tasks import Pay,task,order,initialize,uid,eligible,top
from dav.goal_tool import read
from dav.goal_engine import run
from dav.goal_eval import score,truth,summarize
from dav.impact_engine import Node
from dav.goal142 import trigger

script=runpy.run_path(str(Path(__file__).parents[1]/"scripts"/"run_goal.py"))
Dry=script["Dry"]
execute=script["execute"]


def test_catalog_parity_and_key():
    t=task("smoke",0)
    assert read(t,5,[1,2])==read(dict(t,mode="process"),5,[1,2])
    assert uid(1,[2,3],"a","x",2)!=uid(1,[3,2],"a","x",2)
    assert uid(1,[2,3],"a","x",2)!=uid(1,[2,3],"a","y",2)
    rows=[[1,"E","held","gold","A"],[2,"E","open","blue","Z"]]
    assert eligible(rows)==[2] and top(rows)==[rows[1]]


def test_no_double_count_and_single_leaf():
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p={"rest":[.8,1.]}
    assert trigger(z,p) and abs(p["gain"]-.16)<1e-9
    assert not trigger(z,{"rest":[.1,.1]})
    assert trigger(replace(z,alarm=True),{"rest":[0]})
    assert not trigger(replace(z,peers=1),{"rest":[1]})


def test_online_and_replay():
    t=task("d1",0)
    names=["v141","v142","all142","symbolic"]
    online=execute(t,None,names,["v142"],Dry,True)
    assert online["arms"]["symbolic"]["success"]
    assert len(online["raw"])==3
    for k in names[:3]:
        v=online["arms"][k]
        assert v["live"] and v["tools"]<=7 and v["calls"]<=21
        assert len(online["raw"][k])==v["calls"]+v["tools"]
    r=execute(t,None,names,["v142"],Dry,False)
    again=execute(t,r,names,["v142"],lambda:1/0,False)
    assert not again["new_calls"]
    assert r["arms"]["v142"]["final"]==again["arms"]["v142"]["final"]
    s=summarize([r],names,"v142","v141",["v142"])
    assert s["n"]==1 and s["arms"]["symbolic"]["errors"]==0


def test_order_and_propagation():
    for j in range(8):
        from collections import Counter
        assert set(Counter(tuple(order(i*8+j,[1,2,3])) for i in range(12)).values())=={2}
    t=task("d1",3)
    ref=truth(t);old=ref[:];old[0]=-1
    a={"x":dict(final=old,calls=0)}
    _,bad=score(t,old,a)
    assert bad==t["leaves"] and not a["x"]["success"]
