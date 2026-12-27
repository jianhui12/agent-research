from dav.impact_tasks import task,build,Tools,request_key,eligible
from pathlib import Path
import runpy

Fixed=runpy.run_path(str(Path(__file__).with_name("test_wide_bank.py")))["Fixed"]


def test_distinct_ordered_parent_bindings():
    t=task("d1",3)
    g=Tools(t)
    try:
        assert g.join(4,[1,2])!=g.join(4,[2,1])
        assert g.join(4,[1,2])==g.join(4,[1,2])
        assert len(eligible(g.join(4,[1,2])))>=2
    finally:
        g.close()


def test_real_request_bank_is_unique():
    for ep in range(4):
        r=build(ep,Fixed(),"d1")
        assert r["online_new"]==7 and r["n"]==10
        assert r["parents"][5]==[0,2,3]
        assert len({request_key(z) for z in r["table"]})==r["additional"]
        assert "truth" not in r


def test_sizes():
    assert sum(task("hold",i)["n"] for i in range(96))==1968
    assert len(task("d3",5)["leaves"])==5
