"""独立结构化实验，整流配对。真实模型脚本不读取此模块。"""
from functools import lru_cache
from hashlib import sha256
from multiprocessing import Pool
from random import Random
import json
from .recur_cases import bursts,setbit
from .recur_common import Gate
from .recur_exact import Robust,Schedule
from .recur_live import Grant,bind

GROUPS=("one","two","four","eight","points","long","joint","clean")
ARMS=("regret","even","random","single","eight","prior","none","all",
      "half_gate","first","second","weak","dead")
FIELDS=("correct","wrong","hold","checks","audit","veto","miss","stale","over4","over7")
N=48
W=128
R=64


@lru_cache(maxsize=None)
def prior(n,k,last,lag):
    """两状态马尔可夫假设下最小化期望漏核。last=2 表示没有观察。"""
    if n==k:
        return 0.,True
    p=1/3 if last==2 else 1/3+(last-1/3)*(.625**lag)
    wait=p+prior(n-1,k,last,lag+1)[0]
    if k==0:
        return wait,False
    pay=(1-p)*prior(n-1,k-1,0,1)[0]+p*prior(n-1,k-1,1,1)[0]
    return (pay,True) if pay<=wait else (wait,False)


def choose(arm,feedback,rng):
    n=len(feedback)
    if arm=="even":
        return [j%2==1 for j in range(n)]
    if arm=="random":
        where=set(rng.sample(range(n),n//2))
        return [j in where for j in range(n)]
    if arm in ("none","all"):
        return [arm=="all"]*n
    if arm=="prior":
        k,last,lag=n//2,2,1
        mask=[]
        for j in range(n):
            ask=prior(n-j,k,last,lag)[1]
            mask.append(ask)
            if ask:
                last,lag,k=int(feedback[j]),1,k-1
            else:
                lag+=1
        return mask
    if arm=="regret":
        p=Robust(n,n//2,8,16)
    elif arm in ("eight","single"):
        p=Schedule(n,n//2,8 if arm=="eight" else 1,16)
    else:
        raise ValueError("policy")
    mask=[]
    for j in range(n):
        ask=p.ask()
        mask.append(ask)
        p.update(feedback[j] if ask else None)
    return mask


def environment(key,group):
    r=Random(key)
    if group=="points":
        sample=set(r.sample(range(N),16))
        bad=[int(i in sample) for i in range(N)]
    elif group=="clean":
        bad=[0]*N
    else:
        b=dict(one=1,two=2,four=4,eight=8,long=4,joint=4)[group]
        bad=bursts(N,b,28 if group=="long" else 16,r)
    cases=[]
    for i,x in enumerate(bad):
        # 两个二值商品，用户只说一个。追问只返回被问字段。
        a,miss,h,f=r.randrange(4),r.randrange(2),r.randrange(2),r.randrange(2)
        ask=miss ^ (r.random()<.05)
        draft=setbit(a,miss,0)
        draft=setbit(draft,ask,((a>>ask)&1)^(r.random()<.02))
        m=a^(1<<h)
        mid=setbit(draft,h,((m>>h)&1)^(r.random()<.025))
        true=r.randrange(2)
        z=setbit(m,f,true)
        value=true^x
        parsed=2*(f^(r.random()<.02))+(value^(r.random()<.035))
        sign=2*f+(value if group=="joint" else true)
        hit=int(x and group!="joint")
        yes=r.random()>=.01
        # 脚本环境生成两条潜在动作。签收只返回最新版一个字段。
        cases.append((key*N+i,draft,mid,parsed,sign,hit,x,z,yes))
    return cases


def change(g,order):
    if order[0]!="pending" or type(g)!=int or g not in range(4):
        raise ValueError("invalid or duplicate")
    first,second=g&1,g>>1
    order[:]=["modified",first,second,10*first-6*second]
    return tuple(order)


def path(rows,mask,gate=None,rng=None,s=1.,blind=0):
    ok=wrong=paid=miss=stale=0
    for row,ask in zip(rows,mask,strict=True):
        uid,draft,mid,parsed,sign,hit,bad,goal,yes=row
        grant=Grant(uid)
        for old in (draft,mid):
            grant.sign(old)
            grant.revoke()
            assert not grant.spend(uid,old)
            stale+=1
        if gate is not None and gate.closed:
            continue
        g=bind(mid,sign if ask else parsed)
        paid+=ask
        miss+=bad and not (ask and hit)
        grant.sign(g,yes)
        if not yes:
            assert not grant.spend(uid,g)
            continue
        if gate is not None:
            # 错误和可检性在私有抽签前确定。终审不改提案。
            bad_order=g!=goal
            hidden=bad_order and blind>0
            blind-=int(hidden)
            draw=gate.draw_int(rng.randrange(gate.n-gate.seen))
            red=bool(draw and bad_order and not hidden and rng.random()<s)
            if not gate.finish(red):
                grant.revoke()
                continue
        if not grant.spend(uid,g):
            raise AssertionError("required permit")
        db=["pending"]
        receipt=change(g,db)
        assert not grant.spend(uid,g)
        target=("modified",goal%2,goal//2,(goal%2)*10-(goal//2)*6)
        match=receipt==target and tuple(db)==target
        ok+=match
        wrong+=not match
    return [ok,wrong,len(rows)-ok-wrong,paid,gate.used if gate else 0,
            gate.flags if gate else 0,miss,stale,int(wrong>4),int(wrong>7)]


def one(task):
    group,seed,windows=task
    out={a:[0]*len(FIELDS) for a in ARMS}
    for w in range(windows):
        key=(seed<<12)+w
        rows=environment(key,group)
        feedback=[x[5] for x in rows]
        for a in ARMS[:8]:
            mask=choose(a,feedback,Random("uniform/"+str(key)) if a=="random" else None)
            if a=="regret":
                plan=mask
            y=path(rows,mask)
            out[a]=[b+c for b,c in zip(out[a],y)]
        # 仅否决的等总价基线，以及加购独立终审的敏感性。
        for a,alerts,s,b in (("half_gate",1,1,0),("first",1,1,0),
                             ("second",2,1,2),("weak",1,.8,2),("dead",1,0,0)):
            mask=plan if a!="half_gate" else [False]*N
            y=path(rows,mask,Gate(N,N//2,alerts),Random("gate/"+str(key)),s,b)
            out[a]=[b+c for b,c in zip(out[a],y)]
    return out


def jobs():
    return [(g,9104000+1000*i+j,W) for i,g in enumerate(GROUPS) for j in range(R)]


def paired(groups,other,metric=0,reps=10000):
    diffs=[[r["regret"][metric]-r[other][metric] for r in group] for group in groups]
    assert len(set(map(len,diffs)))==1
    n=len(groups)*len(diffs[0])*N*W
    rng=Random(394000+metric)
    draws=sorted(sum(sum(rng.choices(a,k=len(a))) for a in diffs) for _ in range(reps))
    return [sum(map(sum,diffs)),round(100*draws[reps//40-1]/n,5),round(100*draws[-reps//40-1]/n,5)]


def combine(raw):
    data=[raw[j*R:(j+1)*R] for j in range(len(GROUPS))]
    main=data[:4]
    def aggregate(arr):
        return {a:list(map(sum,zip(*(r[a] for r in arr)))) for a in ARMS}
    r={g:aggregate(x) for g,x in zip(GROUPS,data)}
    r["main"]=aggregate(raw[:4*R])
    ci={a:[paired(main,a,m) for m in (0,1)] for a in ARMS[1:8]}
    ci["strata"]=[paired([y],"even") for y in main]
    return dict(fields=FIELDS,counts=r,delta=ci,
                pairs=[[z["regret"][0],z["even"][0],z["regret"][1],z["even"][1]] for z in raw],
                digest=sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest())


def run(processes=12):
    with Pool(processes) as pool:
        samples=pool.map(one,jobs(),chunksize=2)
    return combine(samples)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
