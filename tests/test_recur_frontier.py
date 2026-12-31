from itertools import product
from math import inf
import pytest
from dav.recur_frontier import value,terms,online,relaxed
from dav.recur_exact import Robust


def brute(n,k,b,l,mode):
    # 不做历史约束压缩。列出完整真错串、其概率整数权重和本串可承受的漏数。
    a=Robust(n,k,b,l)
    examples=[]
    for x in product((0,1),repeat=n):
        q=(1 if x[0] else 2)*8
        for i,j in zip(x,x[1:]):
            q*=((7,1),(2,6))[i][j]
        runs=sum(i and not j for i,j in zip(x,(0,)+x))
        cap=n
        if sum(x)<=l and runs and runs<=b:
            cap=a.curve[runs-1] if mode=="curve" else a.best[runs-1]+a.regret+mode
        examples.append((x,q,cap))
    def solve(i,k,batch):
        if any(m<0 for _,_,m in batch):
            return inf
        if i==n:
            return 0
        ans=inf
        if k:
            ans=sum(solve(i+1,k-1,[(x,p,m) for x,p,m in batch if x[i]==y]) for y in range(2))
        if n-i>k:
            ans=min(ans,sum(p*x[i] for x,p,m in batch)+solve(i+1,k,[(x,p,m-x[i]) for x,p,m in batch]))
        return ans
    return solve(0,k,examples)


@pytest.mark.parametrize("mode",[0,"curve",1])
def test_integral_cost(mode):
    for n in range(1,8):
        for k in range(n+1):
            for l in sorted({n,n//2+1}):
                q=value(n-k,k,2,terms(n,k,3,l,mode))[0]
                assert q==brute(n,k,3,l,mode)


def test_masks():
    for n,k,b,l in ((8,3,2,4),(10,6,3,7),(9,5,4,6)):
        r=Robust(n,k,b,l)
        for mode in (0,"curve"):
            for x in product((0,1),repeat=n):
                mask=online(x,k,b,l,mode)
                assert sum(mask)==k and len(mask)==n
                j=sum(i and not y for i,y in zip(x,(0,)+x))
                if j and j<=b and sum(x)<=l:
                    bound=r.curve[j-1] if mode=="curve" else r.best[j-1]+r.regret
                    assert sum(i and not y for i,y in zip(x,mask))<=bound


def test_no_coverage():
    assert relaxed(5,0,2)[0]==5*8**5
    assert relaxed(0,7,0)[0]==0
