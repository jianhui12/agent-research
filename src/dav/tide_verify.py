"""从归档复算模型分数与全部交互结果。禁止 -O。"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from . import tide_blind as blind, tide_query as query, tide_replay as replay
from . import tide_trial,tide_final
from .tide_run import run_one,emit,FIELDS

ROOT=Path(__file__).resolve().parents[2]/"docs"/"tide"


def read(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf8"))


def model_check():
    d=read("blind100")
    assert blind.summarize(d["rows"])==d["summary"]
    cases={(g,i,z):v for g,i,z,v in d["rows"]}
    paired={}
    for v in ("direct","edit","opaque"):
        x=[(cases[v,i,1],cases["source",i,1]) for i in range(blind.N)]
        paired[v]=[sum(a=="pass" and b=="fail" for a,b in x),
                   sum(a=="fail" and b=="pass" for a,b in x)]
    r=read("replay102")
    assert replay.score(r["rows"])==r["summary"]
    good=route=both=check=veto=0
    for i,val,p in r["rows"]:
        *_,u,v=blind.order(i+782000)
        tag=i%4
        bad=(i//4)%2
        fault=(i//8)%4
        h=tag^(fault+1) if bad and fault<3 else tag
        site=u if bad and fault==3 else v
        good+=int(p is not None and p[0]==tag)
        route+=int(p is not None and p[1]==v)
        both+=int(p==[tag,v])
        check+=int(val=="pass" and not bad)
        veto+=int(p==[h,site] and not bad)
    s=r["summary"]
    assert s["check"]["ok"]==check and s["veto"]["ok"]==veto
    assert s["readback"]["ok"]==s["replace"]["ok"]==both
    q=read("query106")
    assert query.evaluate(q["rows"])==q["summary"]
    diff=sum(a!=b for i,a,b in q["rows"])
    same_wrong=sum(a==b and a!=i%4 for i,a,b in q["rows"])
    for x in d,r,q:
        assert x["gpu_bytes"]>0 and x["model"]==blind.MODEL and x["image"]==blind.IMAGE
        assert x["digest"].split(":")[-1]==blind.DIGEST[blind.MODEL]
    return dict(opaque_to_source=paired["opaque"],edit_to_source=paired["edit"],
                operation=good,route=route,both=both,conflicts=diff,same_wrong=same_wrong,
                keys=blind.N+query.N+replay.N,calls=len(cases)+2*len(q["rows"])+2*len(r["rows"]))


def jobs(d,full):
    assert list(FIELDS)==d["fields"]
    arms={k.split("/")[1] for k in d["paired"]}
    assert len(arms)*len(d["seeds"])==len(d["paired"])
    for key,rows in d["paired"].items():
        scene,arm=key.split("/")
        for j,(seed,r) in enumerate(zip(d["seeds"][scene],rows,strict=True)):
            a=dict(zip(FIELDS,r,strict=True))
            assert a["n"]==d["n"] and a["success"]+a["wrong"]==a["writes"]
            assert a["waste"]+a["used"]==4*d["quota"]
            extra=a["used"]+3*a["pairs"]-4*(a["probes"]+a["anchors"]+a["fresh"]+a["old"])
            assert 0<=extra<=a["probes"]==a["late"]+a["obsolete"]
            assert a["pairs"]<=min(a["old"],a["probes"],64*a["starts"])
            assert a["opens"]<=a["starts"] and a["new"]+a["continuous"]==a["dangerous"]<=a["opens"]
            assert a["safe_ok"]+a["bad_writes"]-a["bad_errors"]==a["success"]
            assert not a["stale"] and not a["blocked"]
            if full or j in (0,len(rows)-1):
                yield (scene,seed,d["n"],d["quota"],arm,d["world"]),r


def verify(full):
    if not __debug__: raise RuntimeError("assertions required")
    result=model_check()
    pending=[]
    used=set()
    reused=set()
    n=visitors=formal=streams=all_seeds=0
    for name,mod in (("dev103",None),("pilot104",None),("trial105",tide_trial),("final108",tide_final)):
        d=read(name)
        if mod:
            assert d["ci"]==mod.summary(d)
        current=[seed for seq in d["seeds"].values() for seed in seq]
        assert len(current)==len(set(current))
        if name=="pilot104":
            reused=used.intersection(current)
            assert reused=={510800+100*i+j for i in range(3) for j in range(4)}
        else:
            assert used.isdisjoint(current)
        for seq in d["seeds"].values():
            for seed in seq:
                used.add(seed)
                if mod:
                    visitors+=d["n"]
                    all_seeds+=1
        count=sum(map(len,d["paired"].values()))
        n+=d["n"]*count
        streams+=count
        if mod: formal+=d["n"]*count
        pending.extend(jobs(d,full))
    with ProcessPoolExecutor(max_workers=16) as ex:
        for (args,r),row in zip(pending,ex.map(run_one,(x[0] for x in pending)),strict=True):
            assert r==row,(args,[(k,i,j) for k,i,j in zip(FIELDS,r,row) if i!=j])
    assert len(used)==420 and all_seeds==364
    return dict(model=result,keys=len(used),dev_overlap=sorted(reused),formal_keys=all_seeds,customers=visitors,
                formal=formal,total=n,streams=streams,replayed=len(pending),full=full)


if __name__=="__main__":
    emit(verify("--all" in sys.argv))
