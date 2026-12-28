from dav.tx_policy import V20,key,action
from dav.op_policy import say
from dav.tx_trial import digest


def test_ticket(monkeypatch):
    a=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    ag=V20([],"",None)
    monkeypatch.setattr(ag,"plan",lambda h,l:a)
    monkeypatch.setattr("dav.op_policy.admissible",lambda h,x:True)
    h=[]
    q=ag.run(h,None)
    assert ag.ticket
    h.extend([("agent",q),("customer","Only if free.")])
    assert ag.run(h,None)!=q and not ag.ticket
    assert ag.trace[-1]["kind"]=="repeat_block"
    assert key(a)!=key(action("cancel_pending_order",order_id="#W1",reason="no longer needed"))


def test_ancestry():
    assert digest(["a","b"])!=digest(["b","a"])
    assert digest(["a","b"])==digest(["a","b"])


def test_timeout_keeps_evidence(tmp_path):
    from dav.tx_trial import Branch,Tape,Expired
    from dav.tau_worker import Q
    import pytest

    class Slow:
        def api(self,*args,**kw):
            meter.charged+=21
            return {"message":{"content":"ok"}}
    tape=Tape()
    for b in [False,True]:
        meter=Branch({Q:Slow()},"X",None,tape,False)
        with pytest.raises(Expired):
            meter("actor",Q,[],5,None)
        assert meter.calls[-1]["shared"]==b
        assert meter.calls[-1]["answer"]
