import pytest
from dav.tide_cal import lower,identify,matched,crossings


def test_silent():
    assert lower(0,0)==0
    assert identify(.08,.08,0.,1.)==(0.,1.)
    assert identify(.08,.08,.75,.004)==pytest.approx((.076/.996,.08/.75))


@pytest.mark.parametrize("p",[0.,.02,.2,.4,.67,.89,.98,1.])
def test_simultaneous(p):
    assert crossings(p,80,.01)<=.01+1e-10


@pytest.mark.parametrize("n",[1,8,23,32,100])
def test_monotone(n):
    assert all(lower(k,n)<=lower(k+1,n) for k in range(n))
    assert all(lower(k,n,.001)<=lower(k,n)<=k/n for k in range(n+1))


@pytest.mark.parametrize("s",[0.,.12,.5,.85,1.])
@pytest.mark.parametrize("slack",[0.,.08])
def test_all_correlations(s,slack):
    p=.1*max(0.,s-slack)
    for both in (min(s,p),max(0.,s+p-1)):
        terms=[(0,0,1-p-s+both),(1,0,p-both),(0,1,s-both),(1,1,both)]
        assert sum(w*matched(y,c,slack=slack) for y,c,w in terms)<=1+1e-12


def test_reject():
    with pytest.raises(ValueError): lower(4,3)
    with pytest.raises(ValueError): matched(1,1,stake=1,slack=.3)
    with pytest.raises(ValueError): identify(.9,.1,.5,.1)
