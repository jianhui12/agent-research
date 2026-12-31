from math import log1p
import pytest
from dav.tide_mix import design,distribution,Mix,hazard


@pytest.mark.parametrize("age",[8,25,110,250,596,740])
def test_rates(age):
    value,pi,b=design(age)
    d=hazard(0,age)
    for r in (.25,.5,.75,1.):
        atoms=distribution(d,r)
        assert all(sum(w*log1p(x*i/100) for w,x in atoms)/(1+.25*r)<=value+1e-8
                   for i in range(100))
    for y in (0,1):
        for c in (0,1):
            assert pi*(1+b*(d*c/pi-y))+(1-pi)*(1-b*y)==pytest.approx(1+b*(d*c-y))


def test_not_purchased():
    t=Mix(1,1,50)
    start=t.log_e
    t.add(100,92,False,None)
    assert start==t.log_e
    t.add(101,93,True,None)
    assert start>t.log_e
