"""从冻结的用户流、预算和随机源逐字段复算。"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .crest_run import FIELDS,ADDED,run,emit
from .crest_trial import SAVE,summary,options,N
from .crest_patch import FILES

def load(name):
    return json.loads((FILES/(name+".json")).read_text())


def rebuild(job):
    idx,part,args=job
    tail=[0,0,0]
    result=run(args,tail)
    return idx,part,result,tail


def ordered(part,d):
    assert d["n"]==N and d["quota"]==512
    assert len({s for a in d["seeds"].values() for s in a})==sum(map(len,d["seeds"].values()))
    if part in ("pilot","cadence"):
        fields=tuple(d["fields"])
        assert fields==(FIELDS+ADDED)[:len(fields)]
        assert d["price"]==5
    else:
        scenes,arms,seeds,price=options(part)
        assert tuple(d["fields"])==SAVE and price==d["price"] and seeds==d["seeds"]
        assert set(d["paired"])=={s+"/"+a for a in arms for s in scenes}
    for k,rows in sorted(d["paired"].items()):
        s,a=k.split("/")
        for i,(z,row) in enumerate(zip(d["seeds"][s],rows,strict=True)):
            vals=dict(zip(d["fields"],row,strict=True))
            assert vals["n"]==N and vals["success"]+vals["wrong"]==vals["writes"]
            assert vals["used"]<=4*d["quota"] and not vals["blocked"] and not vals["stale"]
            assert vals["bad_errors"]<=vals["wrong"]
            yield (k,i),(s,z,N,d["quota"],a,d["price"])


def verify():
    if not __debug__: raise RuntimeError("cannot skip asserts")
    datasets={p:load(p+str(v)) for p,v in (("pilot",116),("cadence",118),
              ("main",119),("stress",119),("double",119),("triple",119))}
    seen=set()
    counts={}
    jobs=[]
    for part,d in datasets.items():
        z={s for x in d["seeds"].values() for s in x}
        if part not in ("double","triple"):
            assert seen.isdisjoint(z)
            seen.update(z)
        else:
            assert d["seeds"]==datasets["main"]["seeds"]
        before=len(jobs)
        jobs.extend((idx,part,params) for idx,params in ordered(part,d))
        counts[part]=len(jobs)-before
    assert len(seen)==448 and sum(counts[k] for k in ("main","stress","double","triple"))==5440
    tails={}
    full={p:{k:[] for k in d["paired"]} for p,d in datasets.items()}
    indices={p:[(FIELDS+ADDED).index(f) for f in d["fields"]] for p,d in datasets.items()}
    with ProcessPoolExecutor(max_workers=28) as ex:
        for (k,i),part,row,tail in ex.map(rebuild,jobs):
            old=datasets[part]["paired"][k][i]
            assert old==[row[j] for j in indices[part]],(part,k,i)
            full[part][k].append(row)
            if part in ("main","stress","double","triple") and k.split("/")[1] not in ("mix","serial"):
                bucket=part+"/"+k.split("/")[1]
                a=tails.setdefault(bucket,[0,0,0,0])
                for u,count in enumerate(tail+[int(tail[0]>0)]):
                    a[u]+=count
    for p,d in datasets.items():
        if "stats" in d:
            extra=dict(d,paired=full[p])
            assert d["stats"]==summary(extra,p)
    return dict(tails=tails,replayed=len(jobs),streams=counts,keys=len(seen),formal=320*N,
                policy_main=3200*N,with_prices=5440*N,total=len(jobs)*N)


if __name__=="__main__":
    emit(verify())
