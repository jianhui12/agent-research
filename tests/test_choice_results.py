"""无需逐户原文即可复核的已发布结果一致性条件。"""
import csv
import json
from math import comb, isclose
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
SETS={"choice44":("v44",54),"extra44":("v44",168),"fresh45":("v45",96),"proof46":("v46",96)}


def read(panel,prefix=""):
    return json.loads((ROOT/"docs"/"choice"/(prefix+panel+".json")).read_text(encoding="utf-8"))


def exact(win,loss):
    k=win+loss
    return min(1.,2*sum(comb(k,i) for i in range(min(win,loss)+1))/2**k)


@pytest.mark.parametrize("panel",SETS)
def test_evidence(panel):
    arm,n=SETS[panel]
    study=read(panel)
    block=read(panel,"block_")
    replay=read(panel,"boundary_")
    for data in (study,block,replay):
        assert data["ledger"]["n"]==n
        for k in ("sha","sha256","pid"):
            assert data["ledger"][k]==study["ledger"][k]
    # 前缀复算按原始轨迹摘要关联，只有主复算和暂停诊断另存任务清单摘要。
    assert block["ledger"]["panel"]==study["ledger"]["panel"]
    assert study["target"]==arm
    assert study["replay"]["calls"]["clone_equal"]==n
    assert study["replay"]["calls"]["cached"]==study["replay"]["empty"]["reward"]==0
    assert study["mechanism"]["events"][arm]["decisions"]==replay["events"]["reproduced"]
    for a,v in study["arms"].items():
        check=block["arms"][a]["summary"]
        assert n==check["n"]==v["n"]
        assert v["strict"]==check["strict"]
        assert v["score"]==study["replay"]["scores"][a]["score"]
        if a!="plain":
            assert v["strict"]<=v["exact_valid_users"]<=v["exact_disclosed_users"]<=v["pool_exact_users"]
            assert v["accepted_grant"]==v["accepted"]
            assert v["ticket_fail"]==v["after_stop"]==0
            assert sum(block["arms"][a]["stage"].values())==n
        if a!=arm:
            effect=study["pairs"][a]["strict"]
            w,t,l=effect["wtl"]
            assert w+t+l==n and w-l==study["arms"][arm]["strict"]-v["strict"]
            assert isclose(exact(w,l),effect["p"])
            assert abs(100*(w-l)/n-effect["delta_pp"][0])<.001
    env=block["envelope"]["overall"]
    assert env["target"]<=env["generation_strict"]<=env["guarded_strict"]<=env["all_strict"]<=n
    assert env["all_strict"]==env["guarded_strict"]+env["plain_only"]
    assert env["all_strict"]+env["uncovered"]==n
    assert env["goal"]==(2*n+4)//5
    assert env["additional_all_strict"]==max(0,env["goal"]-env["all_strict"])
    assert sum(x["all_strict"] for k,x in block["envelope"].items() if k.startswith("model/"))==env["all_strict"]


def test_public_figure_data():
    with (ROOT/"figure"/"opportunity.csv").open(encoding="utf-8",newline="") as stream:
        lines=list(csv.DictReader(stream))
    assert len(lines)==len(SETS)*8
    for x in lines:
        cohort=x["panel"]
        a,n=SETS[cohort]
        assert x["arm"]==a
        data=read(cohort)
        if x["metric"]=="vs_fixed_pp":
            values=data["pairs"]["fixed"+a[1:]]["strict"]["delta_pp"]
            assert [float(x[k]) for k in ("estimate","lower","upper")]==values
        else:
            assert abs(float(x["estimate"])-100*int(x["count"])/int(x["n"]))<.0001
        if x["metric"]=="strict":
            assert int(x["count"])==data["arms"][a]["strict"]
            assert int(x["n"])==n
