"""单段结构化转述失真时，最坏漏核数的可达界。"""
import json
from random import Random
from .crest_live import Lease,scenario
from .crest_patch import combine,FILES
from .crest_orders import read,build,apply


def bound(n,k,length):
    if not (1<=length<=n and 0<=k<=n): raise ValueError("domain")
    for m in range(length):
        if (n-length)//(m+1)+length-m<=k:
            return m
    return length


class Scan:
    def __init__(self,n,k,length):
        self.period=1+bound(n,k,length)
        self.left=k
        self.n=n
        self.hot=False
        self.tick=0
        self.pending=False

    def buy(self):
        if self.pending or self.tick>=self.n: raise ValueError("order")
        self.tick+=1
        self.pending=bool(self.left and (self.hot or self.tick%self.period==0 or
                           self.n-self.tick<self.left))
        self.left-=int(self.pending)
        return self.pending

    def observe(self,disagree):
        if not self.pending: raise ValueError("unpaid")
        self.hot|=bool(disagree)
        self.pending=False


def evaluate(seq,k,length,flip=()):
    a=Scan(len(seq),k,length)
    missed=0
    for j,val in enumerate(seq):
        if a.buy():
            fault=j in flip
            a.observe(bool(val)^fault)
            missed+=int(fault)
        else:
            missed+=int(val)
    assert a.left==0
    return missed


def live(users,rows,execute):
    n=len(rows)
    scan=Scan(n,n//2,56)
    errors=miss=asked=ok=reject=0
    for j,(i,q,draft,code,y,c,fix) in enumerate(rows):
        _,_,field,truth,shown=scenario(users[i][0],i,j,n)
        l=Lease()
        l.approve(draft,True)
        l.change()
        # 模型提案已冻结。采购前不读取真实答复，购入才向选择器反馈。
        reply=shown>>field&1
        if scan.buy():
            asked+=1
            paid=truth>>field&1
            scan.observe(reply!=paid)
            reply=paid
        miss+=int(reply!=(truth>>field&1))
        if draft<0 or code<0:
            reject+=1
            continue
        proposal=combine(draft,field,reply)
        l.approve(proposal,True)
        assert l.consume(proposal) and not l.consume(proposal)
        if execute(users[i][0],proposal,truth): ok+=1
        else: errors+=1
    return [ok,errors,reject,asked,miss]


def trial():
    n,k,m=168,84,56
    box,db=read()
    users=build(db)
    d=json.loads((FILES/"test114.json").read_text())
    def exact(t,p,g):
        return apply(box,t,p)==apply(box,t,g)
    scores={model:live(users,x["rows"],exact) for model,x in d["results"].items()}
    worst=[0,0]
    count=0
    for length in range(1,m+1):
        for start in range(n-length+1):
            row=[int(start<=i<start+length) for i in range(n)]
            v=evaluate(row,k,m)
            assert v<=bound(n,k,m)
            worst[0]=max(worst[0],v)
            worst[1]=max(worst[1],sum(row[::2]))
            count+=1
    r=Random(122081)
    hist={s:[] for s in ("one","two","scatter","noisy","long")}
    for _ in range(4096):
        a=r.randrange(113)
        b=r.randrange(57)
        c=r.randrange(85,141)
        e=r.randrange(81)
        sparse=set(r.sample(range(n),m))
        flip={i for i in range(n) if r.random()<.02}
        for case,control in hist.items():
            if case=="two": seq=[int(b<=i<b+28 or c<=i<c+28) for i in range(n)]
            elif case=="scatter": seq=[int(i in sparse) for i in range(n)]
            elif case=="long": seq=[int(e<=i<e+88) for i in range(n)]
            else: seq=[int(a<=i<a+m) for i in range(n)]
            noise=flip if case=="noisy" else set()
            control.append((evaluate(seq,k,m,noise),sum(seq[::2])+sum(i%2 for i in noise)))
    return dict(live=scores,n=n,k=k,m=m,formula=bound(n,k,m),worst=worst,count=count,
        average={s:[sum(z)/len(z) for z in zip(*v)] for s,v in hist.items()})


if __name__=="__main__":
    print(json.dumps(trial(),sort_keys=True,separators=(",",":")))
