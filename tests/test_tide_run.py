import pytest
from dav.tide_run import schedule,Pool,FIELDS,run_one,SCENES,ARMS,Channel


@pytest.mark.parametrize("scene",SCENES)
def test_rate_constraint(scene):
    cuts,p=schedule(scene,891,24576)
    assert len(p)==24576
    assert cuts[0]==0 and cuts[-1]==24576
    if scene!="burst":
        assert all(p[i]-p[i-1]<=.000160001 for i in range(1,len(p)) if i not in cuts)


def test_distinct():
    p=Pool(210)
    p.batch=list(range(105))
    draws=[p.pick(False)]+[p.pick(True) for _ in range(104)]
    assert sorted(draws)==list(range(105))


@pytest.mark.parametrize("arm",ARMS)
def test_accounting(arm):
    for w in ("relay","dialog"):
        a=dict(zip(FIELDS,run_one(("archive",1104,8192,352,arm,w)),strict=True))
        assert a["used"]<=4*352 and a["old"]>=a["pairs"]
        assert a["probes"]>0 and a["old"]>0
        assert a["success"]>0 and a["n0"]==8192
        assert a["bad_n"]==a["dangerous"]==0
        if arm=="apart": assert a["pairs"]==0
        if w=="dialog": assert a["utterances"]>0


def test_paired_blackout():
    a=dict(zip(FIELDS,run_one(("blind",826,4096,320,"timed","relay")),strict=True))
    assert a["opens"]==a["success"]==0
    c=Channel("blind",1660,106)
    assert not any(c.pair(i,True)[0] or c.pair(i,True)[1] for i in range(106))


@pytest.mark.parametrize("scene",["rise","burst","thin","recur","persistent"])
def test_clock(scene):
    a=dict(zip(FIELDS,run_one((scene,1871,9012,384,"timed","relay")),strict=True))
    assert a["maxage"]<=296 and a["new"]+a["continuous"]==a["dangerous"]
    assert a["bad_writes"]>=a["bad_errors"]


@pytest.mark.parametrize("arm",["serial","parallel"])
def test_limited_legacy(arm):
    for scene in ("thin","switch","persistent","rise"):
        for seed in (501,626,1915):
            a=dict(zip(FIELDS,run_one((scene,seed,8300,318,arm,"relay"))))
            assert a["obsolete"]+a["late"]==a["probes"]
