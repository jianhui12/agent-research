import pytest
from dav.relay_run import FIELDS, run_one, Source, profile


@pytest.mark.parametrize("arm", ["joint","early","flat","fast","plain","v90","streak","trust","dense","static","frozen","pace","fixed"])
def test_closed_loop(arm):
    args = ("varied",111,4096,140,arm)
    r = run_one(args)
    assert r == run_one(args)
    row = dict(zip(FIELDS,r))
    assert row["success"]+row["wrong"] == row["writes"]
    assert row["used"] <= 140 and row["epochs"]==3
    assert row["unsafe_n"]>0


def test_no_contamination_leak():
    source = Source("cluster",789,1000)
    hits = 0
    for i in range(1000):
        hits += source.answer(i,True,False)
        assert hits+6 >= .75*(i+1)
    assert hits==744


@pytest.mark.parametrize("scene", ["archive","collapse","permanent","silent","frequent","clean"])
def test_reset(scene):
    d = dict(zip(FIELDS,run_one((scene,531,12288,264,"joint"))))
    assert d["epochs"] == len(profile(scene,531,12288))-1
    assert d["old"]+d["probes"] <= d["used"]
    if scene in ("silent","clean"):
        assert not d["early"]
    if scene=="collapse":
        assert d["opens"] >= 1 and d["unsafe"]
