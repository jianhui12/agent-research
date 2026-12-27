import runpy
from pathlib import Path
from dav.wide_online import online,order
from dav.wide_bank import task
from dav.wide_eval import evaluate

Fixed=runpy.run_path(str(Path(__file__).with_name("test_wide_bank.py")))["Fixed"]


def test_order_randomized_in_strata():
    for i in range(8):
        assert sum(order(i+8*j,"v122")[0]=="v122" for j in range(8))==4


def test_main_arms_purchase_independent_requests():
    class Count(Fixed):
        def __init__(self):
            self.n=0

        def api(self,*args):
            self.n+=1
            return super().api(*args)

        def infer(self,*args):
            self.n+=1
            return super().infer(*args)
    w=Count()
    r=online(0,w,{"selected":"v122"},"livecheck")
    assert r["common"]>=10 and r["mismatch"]==0
    assert r["additional"]==sum(len(z) for z in r["raw_online"].values())+r["supplement"]
    assert w.n==r["additional"]+r["online_new"]
    a=evaluate(task("livecheck",0),r,["initial","legacy","leaf","full","v122","all_v122","off_v122"])["arms"]
    assert a["v122"]["live"] and a["all_v122"]["live"] and not a["full"]["live"]
