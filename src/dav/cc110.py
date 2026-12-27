"""Pre-allocate the three requests by expected net whole-episode utility."""
from .cc103 import select as direct
from .cc108 import outcome


def scale(old):
    return max((len(str(abs(x))) for x in old if x is not None), default=0)


def select(view, train):
    # Evidence available before any generation. No tier or reference value.
    group=scale(view.old)
    effects=[outcome(ep) for ep in train if scale([o for _,o,d,y in ep])==group]
    n=len(effects)
    # Two no-change pseudo-episodes shrink toward a zero incremental effect.
    value=20*sum(g-3*h for g,h in effects)/(n+2)-.25*3
    view.info.append(dict(scale=group,n=n,net=value))
    return direct(view,train) if value>0 else list(view.old)
