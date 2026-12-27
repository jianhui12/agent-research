"""Test smaller, preallocated subsets under the paired outcome criterion."""
from .cc110 import scale


def gains(ep, mask):
    old=all(o==y for i,o,d,y in ep)
    new=all((d["a"] if mask & (1<<i) and d["a"] is not None else o)==y for i,o,d,y in ep)
    return int(new and not old)-3*int(old and not new)


def select(view, train):
    group=scale(view.old)
    pool=[ep for ep in train if scale([o for _,o,d,y in ep])==group]
    scores=[20*sum(gains(ep,mask) for ep in pool)/(len(pool)+2)-.25*mask.bit_count()
            for mask in range(8)]
    mask=max(range(8),key=lambda k:(scores[k],-k.bit_count(),-k))
    view.info.append(dict(scale=group,n=len(pool),net=scores[mask],mask=mask))
    out=list(view.old)
    for i in range(3):
        if mask & (1<<i):
            a=view.ask(i,"a")
            if a is not None:
                out[i]=a
    return out
