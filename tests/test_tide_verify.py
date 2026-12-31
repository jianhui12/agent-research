import pytest
from dav.tide_verify import read,model_check,jobs
from dav.tide_run import FIELDS


def test_model():
    r=model_check()
    assert r["keys"]==288 and r["calls"]==960


@pytest.mark.parametrize("which",["dev103","pilot104","trial105","final108"])
def test_inventory(which):
    d=read(which)
    j=list(jobs(d,True))
    assert len(j)==sum(map(len,d["paired"].values()))
    assert len(list(jobs(d,False)))==2*len(d["paired"])
    j[0][1][FIELDS.index("used")]+=1
    with pytest.raises(AssertionError): list(jobs(d,False))


def test_independence():
    def keys(name):
        return {seed for items in read(name)["seeds"].values() for seed in items}
    a,b,c,d=map(keys,["dev103","pilot104","trial105","final108"])
    assert len(a&b)==12
    assert not c&d and not (c|d)&(a|b)
    assert len(c|d)==364
    fresh={563000+100*i+j for i in range(6) for j in range(6)}
    assert not fresh&(a|b|c|d)
