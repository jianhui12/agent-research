from types import SimpleNamespace as Obj
import numpy as np
import pytest
from dav.link_audit import differences, reference, catalog_key


def test_never_join_on_index_alone():
    def cat(name):
        return [Obj(actions=[Obj(name=name,kwargs={"order_id":"demo"})])]
    tables={"retail/train":cat("cancel_pending_order"),"retail/dev":cat("modify_pending_order_payment")}
    r=dict(domain="retail",split="dev",index=0,id="retail/dev/0")
    assert reference(tables,r)["name"]=="modify_pending_order_payment"
    with pytest.raises((AssertionError,RuntimeError,ValueError)):
        catalog_key(dict(r,id="retail/train/0"))


def test_exact_paired():
    w=np.full((5000,6),1/6)
    v=differences([1]*6,[0]*6,w)
    assert v["p"]==.03125 and v["wtl"]==[6,0,0]
    x=differences([0,0,1,0,0,0],[0,1,0,0,0,0],w)
    assert x["p"]==1 and x["wtl"]==[1,4,1]
