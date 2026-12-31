"""正式集入口与预定主检验，先校验冻结摘要。"""
from itertools import product
from random import Random
import sys
import json
from .recur_live import run
from .recur_cases import manifest,N,STREAMS

FROZEN={"dev":[8,"ba314d7268e00d5059fc34553e594f79b49c43dcbe5fabc5b2104c6c01c0b00e"],"test":[384,"d301db52a0b028b733fd257275a57e43d103c2a9d9f2d7fbd14ff53f0a85c04a"]}


def paired(a,b,seed=59631):
    if not a or len(a)!=len(b):
        raise ValueError("paired streams")
    diff=[x-y for x,y in zip(a,b)]
    r=Random(seed)
    n=len(diff)
    t=sum(diff)
    more=sum(abs(sum(x*s for x,s in zip(diff,sign)))>=abs(t)
             for sign in product([-1,1],repeat=n))
    samples=sorted(sum(r.choices(diff,k=n)) for _ in range(10000))
    return dict(d=diff,net=t,interval=[round(s*100/(n*N),5) for s in (samples[249],samples[9749])],
                pp=round(t*100/(n*N),5),p=more/2**n)


def confirm(rows):
    assert len(rows)==N*STREAMS
    arms=[]
    for a in (1,2):
        v=[x[a] for x in rows]
        pieces=[v[i:i+N] for i in range(0,len(rows),N)]
        assert all(sum(t[0] for t in block)==24 for block in pieces)
        arms.append([[sum(x[1]==value for x in block) for block in pieces] for value in (1,0,-1)])
    return dict(arms=arms,correct=paired(arms[0][0],arms[1][0]),wrong=paired(arms[0][1],arms[1][1]))


def formal(device):
    if manifest()!=FROZEN:
        raise ValueError("customer set drift")
    out=run("test",device)
    stats={model:confirm(group["rows"]) for model,group in out["results"].items()}
    a,b=sorted(stats,key=lambda k:stats[k]["correct"]["p"])
    stats[a]["holm"]=min(1,2*stats[a]["correct"]["p"])
    stats[b]["holm"]=max(stats[a]["holm"],stats[b]["correct"]["p"])
    out["stats"]=stats
    return out


if __name__=="__main__":
    print(json.dumps(formal(int(sys.argv[1])),sort_keys=True,separators=(",",":")))
