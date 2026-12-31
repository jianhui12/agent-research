import pytest
from dav.tide_query import packet,case,resolve,edit,evaluate,N


def test_groups():
    for i in range(N):
        base,v,target,_=case(i)
        assert edit(base,i%4,v)==target
        x=packet(i,0)[0]
        assert sorted(x)==list(range(4)) and x[::-1]==packet(i,1)[0]


@pytest.mark.parametrize("a",range(4))
@pytest.mark.parametrize("b",range(4))
def test_questions(a,b):
    seen=[]
    g=resolve("dispute",a,b,lambda bit:seen.append(bit) or bool(b&bit))
    assert len(seen)==int(a!=b)
    assert (g^b).bit_count()==max(0,(a^b).bit_count()-1)
    if a!=b: assert resolve("dispute",a,b,lambda bit:None) is None


def test_bound():
    d=evaluate([[i,i%4^1,i%4] for i in range(N)])
    assert d["one"]["wrong"]==N and d["dispute"]["ok"]==N
    assert d["full"]["ok"]==0 and d["full"]["stop"]==N
    assert d["size"]["ok"]==0 and d["color"]["ok"]==N
