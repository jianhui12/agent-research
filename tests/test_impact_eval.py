from pathlib import Path
import runpy
from dav.impact_tasks import task,build,Tools
from dav.impact_eval import evaluate,upper
from dav.impact_engine import context,materialize,policy
from dav.impact_online import online,order

Fixed=runpy.run_path(str(Path(__file__).with_name("test_wide_bank.py")))["Fixed"]


def sample(i=0):
    t=task("d1",i)
    return t,build(i,Fixed(),"d1")


def test_order_balanced():
    for i in range(8):
        assert sum(order(i+8*j,"v132")[0]=="v132" for j in range(12))==6
    assert upper(1,96)<.05<upper(2,96)


def test_joined_graph_updated_once():
    for i in (0,1,3):
        t,r=sample(i)
        a=evaluate(t,r,["initial","leaf","legacy","full","v132"])["arms"]
        assert a["full"]["writes"]==10 and a["full"]["w"]==7
        assert a["full"]["tools"]==(7 if i else 3)
        assert a["v132"]["examined"][0]==0
        assert a["initial"]["tools"]==0
        assert a["leaf"]["w"]==3
        assert a["full"]["merged"]==[0,1,2]


def test_coverage_is_union_not_number_of_paths():
    t,r=sample()
    root=context(t,r["old"],r["meta"],0,set())
    assert root.count==3 and root.loss==4
    z=context(t,r["old"],r["meta"],3,{1})
    assert z.count==2 and z.uncovered==t["weight"][2]
    from dataclasses import replace
    quiet=replace(root,alarm=False)
    assert not policy("legacy")(quiet) and policy("v132")(quiet)


def test_independent_online_arms_and_joint_consistency():
    for i in (0,1):
        r=online(i,Fixed(),{"selected":"v132","others":[]},"livecheck")
        assert r["common"]>=1 and r["mismatch"]==0
        assert sum(map(len,r["raw_online"].values()))+r["supplement"]==r["additional"]
        v=evaluate(task("livecheck",i),r,["initial","leaf","legacy","full","v132"])["arms"]
        assert v["v132"]["live"] and v["full"]["live"] and not v["legacy"]["live"]
