"""All-task, user-cluster paired estimates. Records are joined by task within row."""
import numpy as np


def q90(x):
    return float(np.quantile(x,.90))


def stats(rows,arms):
    groups=sorted(set(r["group"] for r in rows))
    g=np.array([groups.index(r["group"]) for r in rows])
    weights=np.random.default_rng(15219).multinomial(len(groups),
        np.full(len(groups),1/len(groups)),size=5000)[:,g]
    weights=weights/weights.sum(axis=1,keepdims=True)
    def arr(a,k):
        return np.array([r["arms"][a][k] for r in rows])
    def wins(a,b,k="y"):
        diff=arr(a,k)-arr(b,k)
        lo,hi=np.quantile(weights@diff,[.025,.975])
        return [int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum()),
                *[round(float(x)*100,2) for x in [diff.mean(),lo,hi]]]
    base=arr("draft","y")
    result={}
    for a in arms:
        y=arr(a,"y")
        result[a]=dict(ok=int(y.sum()),fail=int(len(rows)-y.sum()),db=int(arr(a,"db").sum()),
            rescue=int((y>base).sum()),harm=int((y<base).sum()),
            avg=round(float(arr(a,"s").mean()),5),p95=round(float(np.quantile(arr(a,"s"),.95)),5),
            e2e=round(float(np.mean(arr(a,"s")+arr("draft","setup"))),5) if a!="archive" else None,
            queries=int(arr(a,"used").sum()),late=int(arr(a,"late").sum()),
            changed=int(arr(a,"changed").sum()),errors=int(arr(a,"errors").sum()))
    candidate=arms[-1]
    compare={b:wins(candidate,b) for b in arms[:-1]}
    common={}
    for b in arms[2:-1]:
        diffs=[]
        for r in rows:
            x,z=(r["arms"][a] for a in (candidate,b))
            j=min(len(x["prefix"]),len(z["prefix"]))-1
            diffs.append(x["prefix"][j]-z["prefix"][j])
        diff=np.array(diffs)
        common[b]=[int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum()),
                   *[round(float(x)*100,2) for x in (diff.mean(),*np.quantile(weights@diff,[.025,.975]))]]
    return dict(n=len(rows),groups=len(groups),arms=result,vs=compare,common=common)
