"""Paid responses for larger, single-parent execution graphs."""
import json
import random
from time import monotonic

from . import real_pilot as rp
from .commit_bank import key, step

BATCH={"livecheck":(12203,2),"smoke":(12201,2), "d1":(12261,12), "d2":(12262,12),
       "d3":(12263,16), "hold":(12291,64)}


def task(kind,ep):
    seed,count=BATCH[kind]
    assert 0<=ep<count
    case=seed*1000+ep
    g=random.Random(case)
    depth={"livecheck":3,"smoke":3,"d1":3,"d2":4,"d3":5,"hold":5+(ep//4)%2}[kind]
    fork=ep%2
    hard=(ep//2)%2
    spec=[[g.randint(88,399) if hard else g.randint(19,99),
           g.randint(11,48) if hard else g.randint(2,9),g.randint(1,99)]]
    parent=[None]
    for layer in range(depth):
        for branch in range(3):
            p=0 if layer==0 else 1+3*(layer-1)+branch
            if fork and layer==depth-1:
                p-=3
            parent.append(p)
            b=g.choice((1,1,1,2,3) if hard else (1,1,2))
            spec.append([None,b,g.randint(1,399 if hard else 99)])
    leaves=sorted(set(range(len(parent)))-set(parent))
    return dict(case=case,episode=ep,parent=parent,spec=spec,leaves=leaves,
                topology="fork" if fork else "chain",tier="hard" if hard else "regular",
                n=len(parent),budgets=[(len(parent)+3)//4,len(parent)+len(leaves)])


def product(a):
    try:
        p=json.loads(a["raw"])["product"]
        if type(p) is int:
            return p
    except (ValueError,TypeError,KeyError):
        pass
    return None


def signals(p,y,c):
    if p is None or y is None:
        return (False,False,False)
    # Necessary conditions only. No reference values or locally generated replacement.
    return (not 0<y-p<10**len(str(c)), (y%10-p%10-c%10)%10!=0,
            (y%9-p%9-c%9)%9!=0)


def call(w,t,role,i,x):
    node="D"+str(i)
    _,b,c=t["spec"][i]
    seed=key(t["case"],role,node,1 if role=="initial" else 2)
    if role=="a":
        r=step(w,role,x,b,c,seed)
    else:
        if role=="initial":
            text=rp.prompt(role,rp.expression([x,b,c],[x]))
        elif role=="add2":
            text=(f"Calculate {c} + {x} as a column addition. Carry to the next digit "
                  "from right to left. Return JSON with integer result. /no_think")
        elif role=="add":
            text=(f"Independently add the integers {x} and {c}. Check the carries. "
                  "Return JSON with integer result. /no_think")
        else:
            raise ValueError(role)
        r=w.infer(text,False,seed)
        r.update(prompt=text,seed=seed)
    return dict(r,role=role,i=i,x=x)


def initialize(w,t):
    log=[]
    for i,p in enumerate(t["parent"]):
        x=t["spec"][0][0] if i==0 else log[p]["value"]
        log.append(call(w,t,"initial",i,x))
    return log


def build(ep,w,kind):
    start=monotonic()
    t=task(kind,ep)
    init=initialize(w,t)
    old=[a["value"] for a in init]
    table={}
    reach=[]
    def get(role,i,x):
        k=role,i,x
        if k not in table:
            table[k]=call(w,t,*k)
        return table[k]
    for i,p in enumerate(t["parent"]):
        ys={old[i]}
        for x in ([t["spec"][0][0]] if i==0 else sorted(reach[p],key=str)):
            a=get("a",i,x)
            y=a["value"]
            if y is None:
                continue
            ys.add(y)
            prod=product(a)
            if any(signals(prod,y,t["spec"][i][2])):
                add=get("add",i,prod)
                if add["value"] is not None:
                    ys.add(add["value"])
        reach.append(ys)
    extra=list(table.values())
    return dict(**t,init=init,table=extra,additional=len(extra),online_new=len(init),
                seconds=monotonic()-start,invalid=sum(a["invalid"] for a in init+extra))
