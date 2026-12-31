from dav.recur_cases import cases, tape, bursts, setbit, DEV, TEST, STREAMS, N
from random import Random
import pytest


def test_group():
    d=list(cases("dev"))
    t=list(cases("test"))
    assert len(t)==384 and len(d)==8
    assert len({x.uid for x in d+t})==392
    assert {x[0] for x in DEV}.isdisjoint(x[0] for x in TEST)
    assert {x.style for x in t}==set(range(6))
    with pytest.raises(ValueError):
        tape("extra",0)


def test_schedule_inputs():
    for s in range(STREAMS):
        a=tape("test",s)
        assert len(a)==N and sum(a)==16
    with pytest.raises(ValueError):
        bursts(8,5,5,Random(1))
    for n in range(1,18):
        for l in range(1,n+1):
            for b in range(1,min(l,n-l+1)+1):
                t=bursts(n,b,l,Random(22))
                assert sum(t)==l and len(t)==n
                assert sum(x and not y for x,y in zip(t,[0]+t))==b


def test_language():
    for c in cases("test"):
        assert c.mid==c.first^(1<<c.mid_f)
        assert setbit(c.mid,c.field,(c.final>>c.field)&1)==c.final
        assert len(set(c.order))==len(set(c.edits))==4
        _,_,last=c.utter()
        true=c.value(c.field,c.final)
        seen=c.value(c.field,c.final^(c.bad<<c.field))
        assert (true==seen)==(not c.bad)
        if c.style==4:
            assert "别给我拿"+c.value(c.field,c.final^((1-c.bad)<<c.field))+"，" in last
        else:
            assert seen in last
        assert c.value(c.miss,c.first) in c.reply(c.miss)
