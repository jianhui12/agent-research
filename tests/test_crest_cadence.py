from itertools import product
import pytest
from dav.crest_cadence import front,schedule,expected,POST
from dav.crest_run import FIELDS,ADDED,run


@pytest.mark.parametrize("k,n,m",[(4,10,5),(5,7,4),(3,9,3),(4,4,9)])
def test_delay(k,n,m):
    best=front(k,n,m)
    for x in product(range(1,m+1),repeat=k):
        if sum(x)!=n: continue
        assert all(sum(best[:j])<=sum(x[:j]) for j in range(1,k+1))
        for p in (.01,.2,.95): assert expected(best,p)<=expected(x,p)+1e-9


@pytest.mark.parametrize("arm",POST)
def test_spend(arm):
    assert len(schedule(arm))==20 and sum(schedule(arm))==384
    z=dict(zip(FIELDS+ADDED,run(("return",682997,8192,360,arm,5)),strict=True))
    assert z["used"]<=1440
    assert not z["blocked"] and not z["stale"]
    if arm=="private": assert z["pair"]==0
    if arm=="quiet": assert z["audit_alarm"]==0


def test_repeat():
    with pytest.raises(ValueError): front(5,2,4)
    with pytest.raises(ValueError): front(2,9,4)
    with pytest.raises(ValueError): schedule("xx")
