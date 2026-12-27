from pathlib import Path
import runpy
from dav.wide_engine import run,index,rule
from dav.wide130 import failed
from dav.wide_extra import extend

data=runpy.run_path(str(Path(__file__).with_name('test_wide_eval.py')))
sample=data["sample"]
Fixed=data["Fixed"]


def test_retry_and_frozen_request_ledger():
    t,r=sample()
    original=len(r["table"])
    extra=extend(t,r,Fixed())
    assert len(r["table"])==original
    assert all(a["role"]=="add2" for a in extra["table"])
    tab=index(r["table"]+extra["table"])
    old=[6]*t["n"]
    a=run(t,old,"v130",lambda *k:tab[k])
    assert any(k[0]=="add2" for k in a["requests"])
    assert a["q"]==t["budgets"][0] and a["final"][0]==17
    assert rule("all_v130").repeat is failed


def test_weak_screen():
    assert failed(1933,193367,67)
    assert not failed(1933,2000,67)
    assert failed(999,None,4)
