"""从冻结生成器和模型整数重建合成对话。按原顺序展示首个满足类别的例子。"""
from pathlib import Path
import json
import sys
from .recur_cases import cases,manifest
from .recur_live import bind,signed


def example(i,c,raw):
    row,a,b=raw
    q,d,m,t,e,_,_=row
    if min(q,d,m,e)<0:
        return None
    alt=bind(m,e)
    fix=bind(m,signed(c))
    expected=[int((fix if buy else alt)==c.final) for buy,ok in (a,b)]
    if expected!=[a[1],b[1]]:
        raise ValueError("observed actions")
    if a[1]>b[1]:
        kind="win"
    elif a[1]<b[1]:
        kind="loss"
    elif a[1]==0 and fix!=c.final:
        kind="carry"
    elif a[1]==0 and not c.bad and fix==c.final:
        kind="read"
    else:
        return None
    p,s,t=c.utter()
    return dict(kind=kind,index=i+1,customer=c.uid,
                dialogue=[p,"那"+c.name(q)+"呢？",c.reply(q),c.both(d),s,c.both(m),t],
                patch=c.name(e//2)+"选"+c.items[e//2][1+e%2],
                bad=c.bad,stamp=c.name(c.field)+"选"+c.value(c.field,c.final),target=c.both(c.final),
                without=c.both(alt),with_receipt=c.both(fix),regret=a,even=b)


def extract(rows,items):
    out={}
    for i,(x,c) in enumerate(zip(rows,items,strict=True)):
        candidate=example(i,c,x)
        if candidate is not None:
            out.setdefault(candidate["kind"],candidate)
    return out


def run(path):
    raw=json.loads(Path(path).read_text())
    if raw["split"]!="test" or raw["manifest"]!=manifest()["test"]:
        raise ValueError("wrong split")
    return {k:extract(v["rows"],cases("test")) for k,v in raw["results"].items()}


if __name__=="__main__":
    print(json.dumps(run(sys.argv[1]),sort_keys=True,separators=(",",":")))
