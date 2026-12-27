import networkx as nx
import pytest

from dav.evidence_pilot import choose, episode, make_task, schedule, support
from dav import real_pilot as rp


class Fixed:
    def infer(self,text,verify,seed):
        return dict(value="fail" if verify else 6,seconds=0.,input=1,output=1,
                    invalid=0,model_s=0.,raw="fixture")


def test_expansion_needs_fresh_evidence_but_local_stays_available():
    g=nx.DiGraph([("p","x2")])
    alerts=[("x1","same"),("x2","same")]
    assert support("raw",g,"p",["x2"],alerts)["allow"]
    assert not support("fresh",g,"p",["x2"],alerts)["allow"]
    assert not support("guard",g,"p",["x2"],alerts)["allow"]
    assert support("guard",g,"x2",["x2"],alerts)["allow"]
    alerts[-1]=("x2","new input")
    assert support("guard",g,"p",["x2"],alerts)["allow"]


def test_nested_or_identical_alarms_cannot_cover_two_branches():
    g=nx.DiGraph([("r","a"),("a","b"),("r","c")])
    def scope(alerts):
        return support("guard",g,"r",["b","c"],alerts)
    assert not scope([("a","1"),("b","2")])["allow"]
    assert not scope([("c","1"),("b","1")])["allow"]
    assert scope([("a","1"),("c","2")])["allow"]
    assert not scope([])["allow"]
    g.add_edge("c","b")
    with pytest.raises(ValueError):
        scope([("c","1")])


def test_calibration_and_frozen_stress():
    data=[dict(tier=schedule("cal",i),initial_errors=i//8) for i in range(16)]
    chosen,_=choose(data)
    assert chosen==["anchor","easy","leaf"]
    with pytest.raises(ValueError):
        choose(data[:-1])
    names=[schedule("dev",i,chosen) for i in range(48)]
    assert [names.count(k) for k in chosen+["mid","hard"]]==[12,12,12,6,6]
    for i in range(0,36,6):
        assert make_task("dev",i,chosen)[2]["specs"]==rp.task(10161,i)[2]["specs"]


def test_real_policy_prefix_and_budget():
    for i in (0,1):
        r=episode("smoke",i,Fixed())
        assert len(r["arms"])==8
        for u in ("raw","fresh","guard","v77_guard"):
            b=r["arms"]["v77" if u=="v77_guard" else "fast"]
            a=r["arms"][u]
            n=len(a["actions"])
            assert a["actions"]==b["actions"][:n]
            assert a["ids"]==b["ids"][:len(a["ids"])]
            assert len(a["ids"])==a["verify"]+a["recover"]
            if a["veto"]:
                assert b["actions"][n]["scope"]>1
                assert a["errors"]==b["actions"][n]["prior"]
            else:
                assert n==len(b["actions"])


def test_calibration_is_generation_only():
    r=episode("cal",1,Fixed())
    assert not r["arms"] and not r["diagnostics"]
    assert len(r["calls"])==7 and all(x["role"]=="initial" for x in r["calls"])
