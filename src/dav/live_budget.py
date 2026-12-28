"""Fixed-budget diagnostic, computed only from full uncensored episode records."""
from argparse import ArgumentParser
import json
from math import comb
from pathlib import Path
import numpy as np

SEED=11027


def count_at(t,y,k,order,seconds,credits):
    # Never skip an expensive task. Once over budget all suffix entries score zero.
    fit=(np.cumsum(t[order],axis=-1)<=seconds)&(np.cumsum(k[order],axis=-1)<=credits)
    return (y[order]*fit).sum(axis=-1)


def compute(rows,arms,seconds=224,credits=24,reps=5000,draws=2048):
    n=len(rows)
    rng=np.random.default_rng(SEED)
    perm=np.argsort(rng.random((draws,n)),axis=1)
    boot=rng.integers(n,size=(reps,n))
    target=arms[-1]
    result={}
    profile={}
    for a in arms:
        t,y,k=[np.array([r["arms"][a][key] for r in rows]) for key in ("s","y","review")]
        assert np.all(t>=0) and np.all((k>=0)&(k<=2))
        price=count_at(t,y,k,perm,seconds,credits)
        curve=[int((y*(t<=cut)).sum()) for cut in (10,15,20,37.5,75)]
        auc=y*np.clip(1-t/75,0,1)
        profile[a]=(t,y,k,auc,price)
        result[a]=dict(seconds=round(float(t.sum()),4),credits=int(k.sum()),cut=curve,
                       auc=round(float(auc.mean()),5),within=round(float(price.mean()),5))
    t,y,k,auc,price=profile[target]
    def ci(v):
        sample=v[boot].mean(axis=1)
        return [round(float(x),5) for x in [v.mean(),*np.quantile(sample,[.025,.975])]]
    for a in arms[:-1]:
        u,z,c,area,scores=profile[a]
        mismatch=int((y!=z).sum())
        small=min(int((y>z).sum()),int((y<z).sum()))
        prob=min(1,2*sum(comb(mismatch,i) for i in range(small+1))/2**mismatch)
        result[a].update(exact_p=round(prob,6),diff_seconds=ci(t-u),
                         diff_reviews=ci(k-c),diff_auc=ci(auc-area),
                         diff_within=round(float((price-scores).mean()),5))
    return result


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("directory",type=Path)
    d=parser.parse_args().directory
    m=json.loads((d/"manifest.json").read_text())
    rows=list(map(json.loads,(d/"panel.jsonl").read_text().splitlines()))
    assert len(rows)==m["done"]==m["total"]==16 and m["phase"]=="hold"
    print(json.dumps(compute(rows,m["arms"])))
