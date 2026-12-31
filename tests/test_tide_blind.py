import pytest
from dav.tide_blind import KINDS,N,prompt,order,summarize


@pytest.mark.parametrize("kind",KINDS)
def test_blind_design(kind):
    for i in range(N):
        good=prompt(i,kind,False)
        bad=prompt(i,kind,True)
        assert good!=bad
        assert (good.splitlines()[1]==bad.splitlines()[1])==(kind!="opaque")
        assert len(set(order(i)))==6
        if kind=="source":
            assert bad.splitlines()[2]==prompt(i,"opaque",True).splitlines()[2]


def test_misses():
    rows=[[g,i,b,None if i==0 else ("pass" if b==0 else "fail")]
          for g in KINDS for i in range(N) for b in (0,1)]
    for x in summarize(rows).values():
        assert x["detect"]==x["correct"]==N-1
        assert x["invalid"]==2 and not x["missed"]
    with pytest.raises(ValueError): summarize(rows[1:])
