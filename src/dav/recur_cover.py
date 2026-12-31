"""多段 + 若干付费共同漏报下，精确搜索全部在线策略的最坏损失。"""
from functools import lru_cache
import json
from .recur_exact import _domain, _least, _Run
from .recur_blind import miss_profile


def cut(n,k,b,l,c,m):
    """None 为平凡，False 为不可行，其他为(合并后的块数, 段数, 额外块数, 容量)。"""
    _domain(n,k,b,l)
    if type(c)!=int or not 0<=c<=k or type(m)!=int or m<0:
        raise ValueError("check bounds")
    if not b or m>=min(l,n-k+c):
        return None
    t=k-l+m+2
    if t<=b+c or m<c:
        return False
    return t,b,c,m-c


def capacity(r,b,c,m):
    """r 个块在子问题 (b,c) 下可容纳总长度的必要上界。"""
    if r<=b+c:
        return m
    x,y=divmod(m,b)
    bound=x*r+y
    if b>1:
        bound=min(bound,r*m//(b+c))
    else:
        bound=min(bound,((r+c)//(1+c))*m)
    return bound


def advance(st,v,b,c):
    # f[i,j] 不限结尾，e[i,j] 强制选中末块；行跨度 c+1。
    f,e=st
    step=c+1
    g=list(f)
    w=[0]*len(e)
    for i in range(step,len(f)):
        w[i]=v+max(f[i-step],e[i-1] if i%step else 0)
        g[i]=max(g[i],w[i])
    return tuple(g),tuple(w)


def possible(st,r,u,b,c,cap):
    f,e=st
    step=c+1
    if f[-1]>cap:
        return False
    if u==0:
        return True
    for i in range(b):
        for j in range(c+1):
            if u>capacity(r,b-i,c-j,cap-f[i*step+j]):
                return False
    return True


def find(n,k,targets):
    """多个 (B,L,C,m) 要求共用同一跳过序列。返回可行证书及已访问前缀数。"""
    specs=[]
    for target in targets:
        spec=cut(n,k,*target)
        if spec is False:
            return None,0
        if spec is not None:
            specs.append(spec)
    specs=tuple(sorted(set(specs)))
    if not specs:
        return (n-k,)+(0,)*k,0
    states=tuple(((0,)*((b+1)*(c+1)),)*2 for _,b,c,_ in specs)

    @lru_cache(maxsize=12000)
    def search(i,u,states):
        if not states:
            return (u,)+(0,)*(k-i)
        todo=specs[-len(states):]
        limit=u
        count=0
        for st,(t,b,c,cap) in zip(states,todo,strict=True):
            if t==i+1:
                if advance(st,u,b,c)[0][-1]>cap:
                    return None
                count+=1
            else:
                if not possible(st,t-i,u,b,c,cap):
                    return None
                f,e=st
                limit=min(limit,cap-max(f[-c-2],e[-2] if c else 0))
        if count:
            return search(i,u,states[count:])
        if u==0:
            return (0,)*(k+1-i)
        # 启发式只改变遍历顺序。无法排序间隔。
        ideal=(u+todo[0][0]-i-1)//(todo[0][0]-i)
        for value in sorted(range(limit+1),key=lambda v:abs(v-ideal)):
            nxt=tuple(advance(st,value,b,c) for st,(_,b,c,_) in zip(states,todo))
            tail=search(i+1,u-value,nxt)
            if tail is not None:
                return (value,)+tail
        return None
    gaps=search(0,n-k,states)
    visits=search.cache_info().misses
    search.cache_clear()
    return gaps,visits


@lru_cache(maxsize=256)
def optimum(n,k,b,l,c):
    v=_least(min(l,n-k+c),lambda m:find(n,k,[(b,l,c,m)])[0] is not None)
    g,yes=find(n,k,[(b,l,c,v)])
    if v:
        neg,no=find(n,k,[(b,l,c,v-1)])
        assert neg is None
    else:
        no=0
    assert g is not None and sum(g)==n-k and len(g)==k+1
    assert miss_profile(g,b,l,c)[c]==v
    return v,g,yes,no


class Protected(_Run):
    def __init__(self,n,k,family):
        self.family=tuple(family)
        if not self.family:
            raise ValueError("nonempty family")
        self.best=tuple(optimum(n,k,*spec)[0] for spec in self.family)
        def solve(e):
            return find(n,k,[(*t,v+e) for t,v in zip(self.family,self.best)])
        self.regret=_least(n,lambda e:solve(e)[0] is not None)
        gaps,self.visits=solve(self.regret)
        self.curve=tuple(miss_profile(gaps,b,l,c)[c] for b,l,c in self.family)
        assert max(m-v for m,v in zip(self.curve,self.best))==self.regret
        super().__init__(gaps)


def report():
    fam=tuple((b,16,c) for b in (1,2,4,8) for c in range(5))
    oracle={f"{b}/{c}":optimum(48,24,b,l,c) for b,l,c in fam}
    z=Protected(48,24,fam)
    return dict(family=fam,oracle=oracle,gaps=z.gaps,best=z.best,curve=z.curve,regret=z.regret,
                visits=z.visits)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,separators=(",",":")))
