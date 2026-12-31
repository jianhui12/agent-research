import pytest
from dav.recur_traces import example,extract
from dav.recur_live import signed
from dav.recur_cases import cases


def test_trace():
    c=next(c for c in cases("test") if c.bad)
    r=[c.miss,c.first,c.mid,0,signed(c)^1,0,1]
    a,b=[1,1],[0,0]
    assert example(0,c,(r,a,b))["kind"]=="win"
    assert example(0,c,(r,b,a))["kind"]=="loss"
    assert extract([(r,b,a)]*2,[c,c])["loss"]["index"]==1
    with pytest.raises(ValueError):
        example(0,c,(r,a,[0,1]))
    r[2]^=1<<(1-c.field)
    assert example(0,c,(r,[1,0],b))["kind"]=="carry"
    r[2]=-1
    assert not example(0,c,(r,a,b))
