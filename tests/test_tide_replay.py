from dav.tide_replay import authorize,case,commit,edit,N,score
import pytest


def test_balance():
    rows=[]
    for i in range(N):
        raw,p,t,x,z=case(i)
        assert (p!=t)==bool((i//4)%2)
        assert edit(raw,i%4,t[4])==t
        assert "待写订单" in x and "待写订单" not in z
        rows.append((i,"pass",[i%4,t[4]]))
    d=score(rows)
    assert d["check"]["wrong"]==64 and d["veto"]["reject"]==64
    assert d["replace"]["ok"]==128 and d["replace"]["repaired"]==64
    with pytest.raises(ValueError): score(rows[1:])


def test_reauthorization():
    _,p,t,_,_=case(5)
    def fail(*a):
        raise AssertionError("unexpected private input")
    decision=authorize("replace",p,t,None,fail)
    assert decision==(3,t)
    assert authorize("readback",p,p,None,lambda x:x==t) is None
    grant=[decision]
    assert commit(grant,2,t) is None
    assert commit(grant,3,t) is None
    assert commit([decision],3,p) is None
    assert commit([decision],3,t)==("receipt",t)
    assert authorize("veto",p,t,"fail",fail) is None
    assert authorize("replace",p,None,None,fail) is None
    from dav.tide_replay import renew
    assert commit(renew(decision,lambda v,x: False),3,t) is None
    assert commit(renew(decision,lambda v,x: v==3),3,t)==("receipt",t)
