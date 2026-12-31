"""核到干净位置后重新求剩余的可行域，按先验均值排序安全行动。"""
from functools import lru_cache
import json
from .recur_exact import Robust,_certificate
from .recur_sim import prior


def reduce_constraints(u,terms):
    # (b,d,m) 等价于最大段数 b、长度上限 m+d、误写限额 m。
    r=set((b,d,m) for b,d,m in terms if b>0 and d>0 and m<u)
    return tuple(sorted(x for x in r if not any(
        y!=x and y[0]>=x[0] and y[1]>=x[1] and y[2]<=x[2] for y in r)))


@lru_cache(maxsize=200000)
def extend(u,k,fam,v):
    """下一次买入前固定跳过 v 笔，是否仍有合规的在线策略。"""
    if not 0<=v<=u or k<=0:
        return False
    need=[]
    for b,d,m in fam:
        if v>m or k<d:
            return False
        need.append((b,m+d,m))
        if b>1:
            need.append((b-1,m+d-v,m-v))
    return _certificate(u-v+k-1,k-1,need) is not None


def move(u,fam,v,h):
    """成交后看到 h 次连续命中，再遇到一次干净。已有误写未知。"""
    terms=[]
    for b,d,m in fam:
        if not h:
            terms.append((b,d,m))
        terms.append((b-1,d-h,m-v))
    return reduce_constraints(u-v,terms)


@lru_cache(maxsize=None)
def preference(u,k,start):
    # 比较首个间隔的均值代价，其后的代价放松为无硬约束时的最小期望。
    vals=[]
    paid=0.
    for v in range(u+1):
        p=(1. if start else 1.-.625**(v+1))/3.
        n=u+k-v-1
        vals.append(paid+(1-p)*prior(n,k-1,0,1)[0]+p*prior(n,k-1,1,1)[0])
        paid+=p
    return tuple(sorted(range(len(vals)),key=lambda v:(round(vals[v],12),v)))


@lru_cache(maxsize=50000)
def step(u,k,fam,start):
    for v in preference(u,k,start):
        if extend(u,k,fam,v):
            return v
    raise AssertionError("infeasible history")


def setup(n,k,b,l):
    r=Robust(n,k,b,l)
    return reduce_constraints(n-k,((j,l-m,m) for j,m in enumerate(r.curve,1)))


def online(feedback,n=48,k=24,b=8,l=16):
    if len(feedback)!=n:
        raise ValueError("horizon")
    fam=setup(n,k,b,l)
    u=n-k
    mask=[]
    while k:
        v=step(u,k,fam,not mask)
        mask.extend([False]*v)
        h=0
        while k:
            j=len(mask)
            mask.append(True)
            k-=1
            seen=feedback[j]
            if type(seen) not in (int,bool) or seen not in (0,1):
                raise ValueError("binary only")
            if not seen:
                fam=move(u,fam,v,h)
                break
            h+=1
        u-=v
    return mask+[False]*u


def verify(n,k,b,l):
    # 在每个可能的首次干净位置分叉，不使用采样。
    @lru_cache(None)
    def walk(u,left,fam,start):
        if left==0 or not fam:
            assert not fam or all(m>=u for _,_,m in fam)
            return 1
        v=step(u,left,fam,start)
        assert extend(u,left,fam,v)
        # 全部命中后尚余 u-v 笔未核实。k>=d 保证该分支满足总量差。
        total=1
        for h in range(left):
            sub=move(u,fam,v,h)
            total+=walk(u-v,left-h-1,sub,False)
        return total
    history=walk(n-k,k,setup(n,k,b,l),True)
    states=walk.cache_info().misses
    walk.cache_clear()
    return [history,states]


if __name__=="__main__":
    print(json.dumps(dict(root=setup(48,24,8,16),certificate=verify(48,24,8,16),
                          clean=online([0]*48),prior_cost=prior(48,24,2,1)[0]),
                     sort_keys=True,separators=(",",":")))
