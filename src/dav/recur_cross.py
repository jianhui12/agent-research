"""独立检查归档分母和主估计。保留按版本拆分的证据。"""
from pathlib import Path
from fractions import Fraction
import json
from .recur_cases import manifest
from .recur_sim import jobs
from .recur_fresh import tasks
from .recur_transfer import jobs as transfer


def read(tag):
    return json.loads((Path("docs/recur")/(tag+".json")).read_text())


def denominator(table,n):
    for arm,row in table.items():
        good,bad,abstain,buys,audits,veto,miss,stale,t4,t7=row
        assert good+bad+abstain==n and stale==n*2
        assert 0<=t7<=t4<=n//48
        assert 0<=veto<=audits<=n//2 and 0<=miss<=n
        assert 0<=buys<=n
        if arm in ("mean","curve","regret","even","single","random","prior","flex","protected","exhaust","eight"):
            assert buys==n//2 and not audits
        assert min(row)>=0


def archive():
    assert read("manifest124")==manifest()
    seeds=[{x[1] for x in stream} for stream in (jobs(),tasks(),transfer())]
    assert list(map(len,seeds))==[512,512,384]
    assert len(set.union(*seeds))==sum(map(len,seeds))
    counts=[]
    for i,tag in enumerate(("sim129","fresh132","transfer135")):
        d=read(tag)
        t=d.get("counts") or {k:r["counts"] for k,r in d["groups"].items()}
        n=0
        width=set()
        for k,r in t.items():
            if k=="main":
                denominator(r,1572864)
                for a,v in r.items():
                    assert v==list(map(sum,zip(*(t[x][a] for x in ["one","two","four","eight"]))))
            else:
                denominator(r,393216)
                n+=393216
                width.add(len(r))
        assert n==6144*len(seeds[i]) and len(width)==1
        counts.append([n,n*width.pop()])
    z=read("sim129")
    rows=z["pairs"][:256]
    a,b=z["counts"]["main"]["regret"],z["counts"]["main"]["even"]
    assert list(map(sum,zip(*rows)))==[a[0],b[0],a[1],b[1]]
    assert a[0]-b[0]==z["delta"]["even"][0][0]
    f=read("fresh132")
    assert sum(f["primary"][:256])==f["delta"]["regret"][0]
    return dict(primary=[a[0]-b[0],a[1]-b[1]],batches=counts,totals=list(map(sum,zip(*counts))))


def certificate():
    f=read("frontier134")
    assert Fraction(f["free"]["expectation"])==Fraction(f["2"]["expectation"])
    x=[Fraction(f[k]["expectation"]) for k in ("free","1","0","curve")]
    assert x==sorted(x)
    exact=read("exact127")["fixed_length"][0]
    cover=read("cover130")
    for i in (exact,cover):
        assert max(u-v for u,v in zip(i["curve"],i["best"]))==i["regret"]
    assert read("risk136")["groups"]["tight"][0]==float(Fraction(read("common127")["risk4"]))
    return dict(extra=float(x[2]-x[0]),tighter=float(x[3]-x[0]))


if __name__=="__main__":
    print(json.dumps(dict(**archive(),**certificate()),sort_keys=True,separators=(",",":")))
