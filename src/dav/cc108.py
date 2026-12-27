"""Estimate whole-episode repair and destruction for a complete proposal."""
from .cc103 import select as direct


def outcome(episode):
    old = all(o==y for _,o,d,y in episode)
    new = all((d["a"] if d["a"] is not None else o)==y for _,o,d,y in episode)
    return int(not old and new),int(old and not new)


def select(view,train):
    out=direct(view,train)
    changed=sum(a!=b for a,b in zip(out,view.old))
    effects=[outcome(ep) for ep in train if any(d["a"] is not None and d["a"]!=o
                                              for _,o,d,y in ep)]
    p=(1+sum(e[0] for e in effects))/(len(effects)+4)
    h=(1+sum(e[1] for e in effects))/(len(effects)+4)
    view.info.append(dict(m=changed,n=len(effects),fix=p,harm=h))
    return out if p>3*h else list(view.old)
