"""补充确认的独立客户与重排策略。"""
from hashlib import sha256
import json
from multiprocessing import Pool
from random import Random
from .recur_sim import environment,choose,path,N,W,R,GROUPS,FIELDS
from .recur_flex import online
from .recur_exact import _Run

METHODS=("flex","regret","single","prior","exhaust","protected","even")
PROTECTED=(2,2,2,2,1,2)+(1,)*13+(0,)*6


def exhaust(tape):
    mask=[]
    hot=False
    left=N//2
    for j in range(N):
        ask=bool(left and (hot or j%3==2 or left==N-j))
        mask.append(ask)
        if ask:
            left-=1
            hot=hot or bool(tape[j])
    return mask


def select(a,tape):
    if a=="flex":
        return online(tape)
    if a=="exhaust":
        return exhaust(tape)
    if a=="protected":
        plan=_Run(PROTECTED)
        mask=[]
        for i in range(N):
            ask=plan.ask()
            mask.append(ask)
            plan.update(tape[i] if ask else None)
        return mask
    return choose(a,tape,None)


def extra(job):
    group,seed=job
    out={a:[0]*len(FIELDS) for a in METHODS}
    for w in range(W):
        rows=environment((seed<<12)+w,group)
        tape=[row[5] for row in rows]
        for a in METHODS:
            v=path(rows,select(a,tape))
            assert v[3]==N//2
            out[a]=[b+c for b,c in zip(out[a],v)]
    return out


def tasks():
    return [(g,9309000+1000*i+j) for i,g in enumerate(GROUPS) for j in range(R)]


def run():
    with Pool(12) as p:
        x=p.map(extra,tasks(),chunksize=2)
    data=[x[i*R:(i+1)*R] for i in range(len(GROUPS))]
    def compare(a):
        diff=[[r["flex"][0]-r[a][0] for r in g] for g in data[:4]]
        rng=Random(41320)
        draws=sorted(sum(sum(rng.choices(d,k=len(d))) for d in diff) for _ in range(10000))
        return [sum(map(sum,diff)),draws[249],draws[9749]]
    def counts(block):
        return {a:list(map(sum,zip(*(r[a] for r in block)))) for a in METHODS}
    table={g:counts(d) for g,d in zip(GROUPS,data)}
    table["main"]=counts(x[:4*R])
    return dict(fields=FIELDS,counts=table,delta={a:compare(a) for a in METHODS[1:]},
                digest=sha256(json.dumps(x,sort_keys=True).encode()).hexdigest(),
                primary=[r["flex"][0]-r["regret"][0] for r in x])


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
