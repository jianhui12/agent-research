"""参考分布、错设及超界的独立转移检验。"""
from random import Random
from multiprocessing import Pool
from hashlib import sha256
import json
from .recur_frontier import online
from .recur_fresh import select
from .recur_sim import environment,path,N,W,R,FIELDS

SCENES=("chain","fast","slow","mixed","late","joint")
ARMS=("mean","curve","flex","regret","prior","single","even")
BATCH=N*W


def sample(key,group):
    if group=="joint":
        return environment(key,group)
    if group=="mixed":
        return environment(key,("one","two","four","eight")[key%4])
    rows=environment(key,"clean")
    rng=Random("transition-"+str(key))
    if group=="late":
        tape=[0]*24+[int(i%3!=2) for i in range(24)]
    else:
        rise=dict(chain=1/8,fast=1/4,slow=1/16)[group]
        tape=[int(rng.random()<1/3)]
        for _ in range(N-1):
            tape.append(int(rng.random()<(1-2*rise if tape[-1] else rise)))
    return [(*r[:3],r[3]^x,r[4],x,x,*r[7:]) for r,x in zip(rows,tape,strict=True)]


def trial(z):
    group,seed=z
    out={a:[0]*len(FIELDS) for a in ARMS}
    for w in range(W):
        rows=sample((seed<<12)+w,group)
        tape=[r[5] for r in rows]
        for a in ARMS:
            mask=online(tape,mode=(0 if a=="mean" else a)) if a in ("mean","curve") else select(a,tape)
            v=path(rows,mask)
            assert v[3]==N//2
            out[a]=[x+y for x,y in zip(out[a],v)]
    return out


def jobs():
    return [(g,9712000+1000*i+j) for i,g in enumerate(SCENES) for j in range(R)]


def run():
    with Pool(12) as p:
        data=p.map(trial,jobs(),chunksize=2)
    groups={}
    for i,g in enumerate(SCENES):
        d=data[i*R:i*R+R]
        nums={a:list(map(sum,zip(*(row[a] for row in d)))) for a in ARMS}
        delta={}
        for a in ARMS[1:]:
            r=Random(317)
            x=[row["mean"][0]-row[a][0] for row in d]
            draws=sorted(sum(r.choices(x,k=R)) for _ in range(10000))
            delta[a]=[sum(x),draws[249],draws[9749]]
        groups[g]=dict(counts=nums,delta=delta)
    return dict(fields=FIELDS,groups=groups,
                digest=sha256(json.dumps(data,sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
