import pytest
from math import log
from dav.tide_fresh import hazard,Ticket,stake
from dav.tide_cal import matched


@pytest.mark.parametrize("u,v",[(.1,.02),(.98,.01),(.8,.005),(.99,.08),(.3,0.)])
@pytest.mark.parametrize("d",[0.,.02,.1])
def test_robust_predicted(u,v,d):
    def gain(b,z):
        p=(1-u-v+z,u-z,v-z,z)
        return sum(w*log(matched(i//2,i%2,d,b)) for i,w in enumerate(p))
    z=max(0.,u+v-1)
    b=stake(u,v,d)
    assert gain(b,z)<=gain(b,min(u,v))+1e-8
    assert max(gain(i/100,z) for i in range(100))<=gain(b,z)+1e-9


def test_no_reuse():
    t=Ticket(1,1,20)
    t.add(40,31,0,1)
    with pytest.raises(ValueError): t.add(45,31,0,1)
    with pytest.raises(ValueError): t.add(45,46,0,1)
    with pytest.raises(ValueError): t.add(317,41,0,1)
    assert hazard(30,400,1.)==0


def test_late():
    a,b=Ticket(1,1,0),Ticket(1,1,0,mode="raw")
    for i in range(140):
        for t in (a,b):
            if not t.open and t.add(i+8,i,0,1):
                t.opened=i
    assert a.open and b.open and a.opened>b.opened
    with pytest.raises(ValueError): b.add(200,199,0,1)


def test_total():
    from math import exp
    assert sum(exp(Ticket(j,k,0).log_e) for j in range(1,70) for k in range(1,50))<.02
