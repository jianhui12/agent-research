from dav.crest_patch import combine,arm,MODES
from dav.crest_live import scenario
import pytest


def test_combine():
    for draft in range(4):
        for k in (0,1):
            for answer in (0,1):
                q=combine(draft,k,answer)
                assert (q>>k)&1==answer
                assert (q^draft) & (2-k)==0
    with pytest.raises(ValueError): combine(4,0,1)


@pytest.mark.parametrize("mode",MODES)
def test_route(mode):
    users=[[None]]*10
    rows=[]
    for j in range(10):
        x,h,k,z,t=scenario(None,j,j,10)
        rows.append((j,h,x,t,0,1,t))
    codes,obs=arm(rows,mode,users,lambda t,a,b:int(a==b))
    assert sum(obs[:3])==10
    if mode=="relay": assert codes.count(0)==3
    if mode in ("source","required"): assert codes.count(1)==10
    if mode in ("alarm","random"): assert obs[3]==5
