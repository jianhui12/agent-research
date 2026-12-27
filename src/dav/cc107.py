"""Conditional joint estimate with evidence from a distinct prompt route."""
from .cc105 import events
from .cc106 import estimate


def pattern(old,a,b):
    return "same-new" if a==b else "same-old" if old==b else "other"


def select(view, train):
    pool = events(train)
    out = list(view.old)
    for i,old in enumerate(view.old):
        a = view.ask(i,"a")
        if a is None or a==old:
            continue
        k = pattern(old,a,view.ask(i,"b"))
        cell = [x for x in pool if pattern(x[0],x[1]["a"],x[1]["b"])==k]
        fix,harm = estimate(cell)
        view.info.append(dict(i=i,pattern=k,n=len(cell),fix=fix,harm=harm))
        if fix > 3*harm:
            out[i]=a
    return out
