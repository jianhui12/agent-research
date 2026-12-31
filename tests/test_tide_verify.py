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
