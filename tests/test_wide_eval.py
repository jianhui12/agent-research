import runpy
from pathlib import Path
from dav.wide_bank import build,task
from dav.wide_engine import run,index,rule
from dav.wide_eval import evaluate,upper
from dav.wide122 import anomaly

Fixed=runpy.run_path(str(Path(__file__).with_name("test_wide_bank.py")))["Fixed"]


def sample(i=0):
    return task("d1",i),build(i,Fixed(),"d1")


def test_copy_probe_and_contract():
    assert anomaly(2,12,12,1,5,False)
    assert not anomaly(2,12,16,1,5,False)
    assert not rule("legacy").probe(2,12,12,1,5,False)
    assert anomaly(1,12,11,1,5,False)
    assert .045<upper(0,64)<.046 and upper(1,64)>.05


def test_compare_graph_transaction():
    for i in (0,1):
        t,r=sample(i)
        a=evaluate(t,r,["initial","leaf","legacy","full","v122","all_v122"])["arms"]
        assert a["full"]["w"]==t["n"] and a["full"]["writes"]==t["n"]
        assert a["full"]["final"]==a["all_v122"]["final"]==a["v122"]["final"]
        assert a["v122"]["w"]==len(t["leaves"])+t["n"]
        assert a["initial"]["calls"]==0
        assert a["leaf"]["writes"]==len(t["leaves"])


def test_replay_old_parent_on_changed_branch_only():
    t,r=sample()
    tab=index(r["table"])
    old=[6]*t["n"]
    tab["a",0,t["spec"][0][0]]["value"]=6
    a=run(t,old,"v122",lambda *k:tab[k])
    assert 0 not in a["sources"] and len(a["sources"])==3
    assert a["writes"]==9
