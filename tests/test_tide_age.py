from math import log1p
from dav.tide_age import table,WINDOWS,one,D,M,BOUND


def test_affordable():
    a,b=[table(w) for w in WINDOWS.values()]
    assert sum(log1p(x*y) for x,y in a)<BOUND<sum(log1p(x*y) for x,y in b)
    assert WINDOWS["back"]+M-1+8==D


def test_failures():
    _,r=one(("missing",12))
    for v in r.values(): assert v==[0,0,250]
    _,r=one(("sudden",14))
    assert r["back"][0]>200
