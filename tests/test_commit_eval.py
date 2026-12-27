from dav.commit_bank import LEAVES
from dav.commit_eval import arm, bootstrap, compare, materialize, supply
from dav.commit_policy import View, propose


def row():
    data = {}
    for k in LEAVES:
        data[k]=dict(old=7,requests={name:dict(value=v,seconds=0.,input=3,output=1)
                         for name,v in zip("qrab",("fail",6,8,8))})
    return dict(case=10161000,episode=0,topology="fanout",tier="anchor",
                initial_values=[7]*7,base={"none":{"errors":3}},panel=data,
                initial=dict(seconds=0.),answers=[8,8,8])


def test_staged_values_and_fee():
    r=row()
    assert materialize(r,[7,9,7])==[7,9,7]
    a=arm(r,"v102",[])
    assert a["saved"]==1 and a["q"]==a["w"]==3 and a["j"]==1.5
    assert a["writes"]==3
    assert supply([r])["totals"]["possible"]==1


def test_no_truth_and_invalid_abstains():
    r=row()
    del r["answers"],r["base"]
    r["panel"]["D4"]["requests"]["a"]["value"]=None
    r["panel"]["D5"]["requests"]["q"]["value"]="pass"
    v=View(r)
    assert propose("v102",v,[])==[7,7,8] and len(v.trace)==5
    assert not hasattr(v,"answers")


def test_no_signal_no_promotion():
    r=row()
    a=arm(r,"v102",[])
    d=compare([a],[a],bootstrap([r]))
    assert not d["pass_dev"] and d["p"]==1 and d["saved"][4]==1


def test_vote_is_a_control_not_a_version():
    assert arm(row(),"vote",[])["saved"]==1
    assert arm(row(),"always_a",[])["calls"]==3
