import runpy
from pathlib import Path

from dav.source_bank import build
from dav.source_eval import evaluate,arm
from dav.source_policy import View

Fixed=runpy.run_path(str(Path(__file__).with_name("test_source_bank.py")))["Fixed"]


def sample(i=0):
    return build((i,None),Fixed(),"extra")


def test_identical_ledger_and_rebound_versions():
    for i in (0,1):
        r=sample(i)
        a=evaluate(r,["none","root","root7","near","random","v103","v112"],"v112")["arms"]
        assert a["v112"]["accepted"]==[0] and a["v112"]["writes"]==10
        assert a["root7"]["w"]==7 and a["root"]["w"]==a["shadow"]["w"]==10
        assert a["v103"]["w"]==3 and a["v103"]["final"]==a["shadow"]["final"]
        assert a["root7"]["final"]==a["root"]["final"]==[7]*7
        assert a["v112"]["requests"][-1]==("a",6,7)


def test_agreement_does_not_imply_ancestor_correct():
    r=sample()
    for j in (4,5,6):
        r["table"][j][0]["value"]=6
    assert arm(r,"v112")["tried"]==[]
    assert arm(r,"root")["final"]!=arm(r,"v112")["final"]


def test_cache_key_uses_parent_and_partial_closure_cannot_commit():
    r=sample(1)
    v=View(r)
    for x in (6,6,7):
        v.read(4,x)
    assert len(v.billing()[0])==2
    r["table"][6][1]["value"]=None
    a=arm(r,"v112")
    assert a["accepted"]==[] and a["w"]==10 and a["rejected"]==[0]
    assert a["final"]==arm(r,"v103")["final"]


def test_no_reference_values_or_error_labels_in_policy():
    r=sample()
    a=arm(r,"v112")
    r["truth"]=[None]*7
    r["tier"]="different"
    assert arm(r,"v112")["requests"]==a["requests"]
