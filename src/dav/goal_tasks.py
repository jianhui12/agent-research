"""Independent graph seeds, observable directory features and paid request ledger."""
from hashlib import sha256
from random import Random
from time import monotonic
from itertools import permutations
import json
from .commit_bank import key
from .impact_tasks import prompt
from .goal_tool import read

BATCH={"smoke":(14201,2,2),"livecheck":(14203,2,3),"d1":(14261,12,3),
       "d2":(14262,12,4),"d3":(14263,16,5),"hold":(14291,96,6)}


def task(part,ep):
    seed,n,w=BATCH[part]
    assert 0<=ep<n
    if part=="hold":
        w+=2*(ep//4%2)
    case=seed*1000+ep
    tier="hard" if (ep//2%2 if n>2 else True) else "mixed"
    mode="process" if ep%2 else "direct"
    parents=[[] for _ in range(w+1)]
    parents.extend([0,j+1]+([(j+1)%w+1] if j%2 else []) for j in range(w))
    parents.extend([[w+j+1] for j in range(w)])
    priority=Random(case).randrange(w)
    return dict(part=part,case=case,w=w,episode=ep,tier=tier,mode=mode,parents=parents,
                family="sql",weight=[1+int(j==priority) for j in range(w)],n=3*w+1,
                leaves=list(range(2*w+1,3*w+1)),budgets=[2*(2*w+1),2*w+1])


def order(ep,names):
    perms=list(permutations(names))*2
    Random(14291+ep%8).shuffle(perms)
    return list(perms[ep//8])


def eligible(rows):
    return [r[0] for r in rows if r[1:3]==["E","open"]]


def top(rows):
    ok=[r for r in rows if r[1:3]==["E","open"]]
    for band in ("gold","red","blue"):
        pool=[r for r in ok if r[3]==band]
        if pool:
            return pool
    raise ValueError("empty directory")


def describe(rows,y,fee,tool):
    valid=eligible(rows)
    best=top(rows)
    return dict(choices=len(valid),alarm=y not in valid,better=y in valid and y not in [b[0] for b in best],
        peers=sum(b[0]==y for b in best)*len(best),cost=fee,tool=tool,
        count=len(best),members=[r[0] for r in best])


def uid(i,ps,role,text,seed):
    return sha256(json.dumps([i,ps,role,text,seed],separators=(",",":")).encode()).hexdigest()


class Pay:
    def __init__(self,t,worker,bank,live=False):
        self.t=t
        self.worker=worker
        self.bank=bank
        self.live=live
        self.paid={}
        self.extra=0.
        self.loader_s=0.
        self.fresh=0
        self.used_tools=0
        self.tool_time=0.
        self.new_tool_time=0.

    def get(self,i,ps,role,text=""):
        sql=role=="tool"
        seed=key(self.t["case"],role,"D"+str(i),1 if role=="initial" else 2)
        k=uid(i,ps,role,text,seed)
        assert k not in self.paid
        if k not in self.bank:
            if sql:
                start=monotonic()
                value=read(self.t,i,ps)
                z=dict(value=value,seconds=monotonic()-start)
                self.used_tools+=1
                self.new_tool_time+=z["seconds"]
            else:
                before=monotonic()
                worker=self.worker()
                self.loader_s+=monotonic()-before
                z=worker.infer(text,False,seed)
                self.fresh+=1
            self.bank[k]=dict(z,i=i,ps=list(ps),role=role,prompt=text,seed=seed)
        else:
            assert not self.live
            self.extra+=self.bank[k]["seconds"]
        z=self.bank[k]
        self.paid[k]=z
        if sql:
            self.tool_time+=z["seconds"]
        return z

    def stats(self):
        ls=[z for z in self.paid.values() if z["role"]!="tool"]
        return dict(loader_s=self.loader_s,requests=list(self.paid),tools=len(self.paid)-len(ls),tool_s=self.tool_time,
            calls=len(ls),tokens=sum(z["input"]+z["output"] for z in ls),
            invalid=sum(z["invalid"] for z in ls),model_s=sum(z["model_s"] for z in ls),
            service=sum(z["seconds"] for z in ls),live=self.live)


def initialize(t,pay):
    start=monotonic()
    old=[];meta=[]
    for i in list(range(t["w"]+1))+t["leaves"]:
        ps=[old[p] for p in t["parents"][i-t["w"]]] if i>t["w"] else []
        z=pay.get(i,ps,"tool")
        r=pay.get(i,ps,"initial",prompt(z["value"],"initial"))
        old.append(r["value"])
        meta.append(describe(z["value"],r["value"],r["seconds"],z["seconds"]))
    return dict(old=old,meta=meta,init=pay.stats(),init_s=monotonic()-start-pay.loader_s)
