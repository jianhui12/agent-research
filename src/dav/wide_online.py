"""Independent live comparison, followed by secondary controls on a shared response table."""
from random import Random
from time import monotonic
from .wide_bank import task,call,initialize
from .wide_engine import run


def order(case_index,name):
    # Four AB and four BA within each of the eight size x topology x difficulty cells.
    flips=[0]*4+[1]*4
    Random(12291+case_index%8).shuffle(flips)
    pair=[name,"all_"+name]
    if flips[case_index//8]:
        pair.reverse()
    return pair


def online(ep,w,freeze,kind="hold"):
    start=monotonic()
    t=task(kind,ep)
    init=initialize(w,t)
    old=[z["value"] for z in init]
    name=freeze["selected"]
    pair=order(ep,name)
    if kind=="livecheck" and ep==1:
        pair=order(0,name)[::-1]
    online_arms={}
    raw={}
    for arm in pair:
        fresh=[]
        def independent(*k):
            z=call(w,t,*k)
            fresh.append(z)
            return z
        result=run(t,old,arm,independent,live=True)
        assert len(fresh)==result["calls"]
        raw[arm]=fresh
        online_arms[arm]=result
    pool={}
    mismatch=0
    common=0
    for arm in ("all_"+name,name):
        for z in raw[arm]:
            k=z["role"],z["i"],z["x"]
            if k in pool:
                common+=1
                mismatch+=int(z["raw"]!=pool[k]["raw"])
            else:
                pool[k]=z
    # Secondary comparisons have separately billed queries and simulated latency.
    supplement=[]
    def shared(*k):
        if k not in pool:
            z=call(w,t,*k)
            supplement.append(z)
            pool[k]=z
        return pool[k]
    for ctrl in ("leaf","legacy","full","off_"+name):
        run(t,old,ctrl,shared)
    all_calls=raw[name]+raw["all_"+name]+supplement
    return dict(**t,init=init,order=pair,table=list(pool.values()),online=online_arms,
                raw_online=raw,common=common,mismatch=mismatch,supplement=len(supplement),
                additional=len(all_calls),online_new=len(init),
                seconds=monotonic()-start,invalid=sum(z["invalid"] for z in init+all_calls))
