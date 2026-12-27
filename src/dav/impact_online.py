"""Balanced, independent worker requests followed by charged auxiliary replays."""
from time import monotonic
from random import Random
from .impact_tasks import task,initialize,response,signature,request_key
from .impact_engine import run


def order(i,name):
    flip=[0]*6+[1]*6
    Random(13291+i%8).shuffle(flip)
    return ["full",name] if flip[i//8] else [name,"full"]


def online(ep,w,freeze,kind="hold"):
    start=monotonic()
    t=task(kind,ep)
    r=initialize(w,t)
    name=freeze["selected"]
    pair=order(ep,name)
    if kind=="livecheck" and ep==1:
        pair=order(0,name)[::-1]
    scores={}
    raw={}
    for arm in pair:
        log=[]
        def independent(*args):
            z=response(w,t,*args)
            log.append(z)
            return z
        v=run(t,r["old"],r["meta"],arm,independent,live=True)
        assert v["calls"]==len(log)
        scores[arm]=v
        raw[arm]=log
    pool={}
    common=mismatch=0
    for arm in ("full",name):
        for z in raw[arm]:
            k=request_key(z)
            if k in pool:
                common+=1
                mismatch+=int(pool[k]["value"]!=z["value"])
            else:
                pool[k]=z
    extra=[]
    def shared(*args):
        k=signature(*args)
        if k not in pool:
            z=response(w,t,*args)
            pool[k]=z
            extra.append(z)
        return pool[k]
    for ctrl in ["leaf","legacy"]+freeze["others"]:
        run(t,r["old"],r["meta"],ctrl,shared)
    all_paid=raw[name]+raw["full"]+extra
    return dict(**t,**r,order=pair,table=list(pool.values()),online=scores,raw_online=raw,
        common=common,mismatch=mismatch,supplement=len(extra),additional=len(all_paid),
        seconds=monotonic()-start,invalid=sum(z["invalid"] for z in r["init"]+all_paid))
