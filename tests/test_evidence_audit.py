from pathlib import Path
import runpy

import numpy as np

from dav.evidence_pilot import episode


scripts = Path(__file__).resolve().parents[1] / "scripts"
audit = runpy.run_path(str(scripts / "analyze_evidence.py"))
replay = runpy.run_path(str(scripts / "evidence_replay.py"))


class AllFail:
    def infer(self,text,verify,seed):
        return dict(value="fail" if verify else 6,seconds=0.,input=1,output=1,
                    invalid=0,model_s=0.,raw="fixture")


def test_replay_and_online_agree():
    rows=[episode("smoke",i,AllFail()) for i in range(2)]
    for name,parent in audit["REF"].items():
        mode="guard" if name=="v77_guard" else name
        replay["evaluate"](rows,parent,mode,name)


def test_bootstrap_keeps_strata_and_sign():
    rows=[dict(tier="a",topology="t")]*2+[dict(tier="b",topology="t")]
    idx=audit["bootstrap"](rows)
    assert idx.shape==(10000,3) and (idx[:,-1]==2).all()
    dc=audit["paired"]([-1,0,1],np.array([[0,1,2]]),False)
    assert dc==[0.,0.,0.,1,1,1]


def test_primary_needs_initial_success_and_actual_damage():
    a=dict(failed=1,errors=1,j=20.75,ids=[0,1,2],verify=1,recover=2,
           planning_s=0,seconds=0,veto=None,
           actions=[dict(act="verify",v="x",wrong=False,label="fail"),
                    dict(act="recover",scope=2,prior=0,post=1,status="committed",
                         gate=dict(active=["x"]))])
    r=dict(initial_errors=0,initial={"seconds":0},arms={"fast":a})
    assert audit["measure"](r,"fast")["primary"]==1
    r["initial_errors"]=1
    assert audit["measure"](r,"fast")["primary"]==0
    r["initial_errors"]=0
    a["actions"][0]["wrong"]=True
    assert audit["measure"](r,"fast")["primary"]==0
