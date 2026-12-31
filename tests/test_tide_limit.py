from dav.tide_limit import SCENES,N,schedule,SEEDS,execute,FIELDS
from dav.tide_verify import read


def test_horizon():
    for z in SEEDS:
        a,b,c,d=[schedule(s,z,N)[1] for s in SCENES]
        assert a==b==c and a!=d
        for i in (0,N//2):
            assert a[i+3199]==.3 and d[i+1699]==0 and d[i+1760]==.3


def test_new_keys():
    for name in ("dev103","pilot104","trial105","final108"):
        assert all(set(SEEDS).isdisjoint(v) for v in read(name)["seeds"].values())
    assert min(SEEDS)>563505


def test_obscured():
    for s in ("dark","biased"):
        d=dict(zip(FIELDS,execute((s,576800,N,512,"mix","dialog"))))
        assert d["bad_n"]>=6400
        if s=="dark": assert not d["opens"]
