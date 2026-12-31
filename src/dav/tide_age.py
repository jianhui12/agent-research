"""固定成交时点的三种可用窗口与突变边界。"""
from random import Random
from math import log, log1p
from concurrent.futures import ProcessPoolExecutor
from .tide_fresh import hazard,stake
from .relay_run import emit

D,COUNT,M=512,16000,96
WINDOWS={"front":0,"back":D-M-7}
CASES=("healthy","ramp","constant","sudden","missing","mismatch")
BOUND=-log(.007)


def table(start):
    out=[]
    for i in range(start,start+M):
        d=hazard(i,D)
        out.append((d,stake(.9,.005,d)))
    return out


def one(job):
    scene,key=job
    r=Random(f"age/{key}")
    result={}
    for win,start in WINDOWS.items():
        weights=table(start)
        z=[0]*3
        for _ in range(250):
            logs=[0.,0.,0.]
            yes=[False]*3
            for i,(d,b) in enumerate(weights):
                p={"healthy":.004,"ramp":d,"constant":.10,"sudden":0.,
                   "missing":.10,"mismatch":.10}[scene]
                s=0 if scene=="missing" else .9
                y=r.random()<(0 if scene=="mismatch" else p*s)
                c=r.random()<s
                logs[0]+=log1p(b*(d*c-y))
                logs[1]+=log1p(stake(.9,.005,.10)*(.10*c-y))
                logs[2]+=log(.005/.075 if y else .995/.925)
                for j in range(3):
                    yes[j]|=logs[j]>=BOUND
            for j,v in enumerate(yes): z[j]+=v
        result[win]=z
    return scene,result


def run():
    out={scene:{w:[0,0,0] for w in WINDOWS} for scene in CASES}
    with ProcessPoolExecutor(max_workers=12) as e:
        for scene,r in e.map(one,[(s,j) for s in CASES for j in range(COUNT//250)]):
            for w in WINDOWS: out[scene][w]=[a+b for a,b in zip(out[scene][w],r[w])]
    return dict(total=COUNT,reports=M,order=["fresh","ignore","assume"],alpha=.007,counts=out)


if __name__=="__main__":
    emit(run())
