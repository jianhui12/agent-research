"""场景等权、每场景整流配对重抽。"""
from .tide_run import FIELDS
from random import Random
from math import ceil


def compare(d,a,b,scenes,reps=10000):
    q=Random(611040)
    names=("pp","tail","wrong10k","danger_pp","cost")
    raw=[]
    j=[FIELDS.index(k) for k in ("success","wrong","dangerous","used")]
    win=tie=0
    for s in sorted(scenes):
        rows=[]
        for x,y in zip(d["paired"][s+"/"+a],d["paired"][s+"/"+b],strict=True):
            win+=int(x[0]>y[0])
            tie+=int(x[0]==y[0])
            rows.append((x[0],y[0],x[j[1]]-y[j[1]],int(x[j[2]]>0)-int(y[j[2]]>0),x[j[3]]-y[j[3]]))
        raw.append(rows)
    def score(resample):
        p=t=e=h=c=0.
        for rows in raw:
            n=len(rows)
            m=ceil(n/4)
            x,y,z,w,u=zip(*(q.choices(rows,k=n) if resample else rows))
            p+=(sum(x)-sum(y))/n
            t+=(sum(sorted(x)[:m])-sum(sorted(y)[:m]))/m
            e+=sum(z)/n
            h+=sum(w)/n
            c+=sum(u)/n
        l=len(raw)
        scale=100/d["n"]/l
        return p*scale,t*scale,e*scale*100,h*100/l,c/4/l
    observed=score(False)
    result=dict(win=win,tie=tie)
    for k,x,v in zip(names,observed,zip(*(score(True) for _ in range(reps)))):
        z=sorted(v)
        result[k]=[round(y,5) for y in (x,z[int(.025*reps)],z[int(.975*reps)-1])]
    return result


def contrasts(data,main,arms,reference,scenes):
    out={main+"/"+a:compare(data,main,a,scenes) for a in arms if a!=main}
    for s in scenes:
        out[s]=compare(data,main,reference,[s])
    return out
