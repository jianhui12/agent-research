"""Re-use a sufficient certificate only under the identical input binding."""
from .goal148 import shortlist
from .goal150 import resolve,trigger as paid


def certificates(t,initial):
    known=set()
    for z in initial["raw"].values():
        if z["role"]!="tool":
            continue
        i=z["i"]
        j=i if i<=t["w"] else i-t["w"]
        m=initial["meta"][j]
        if m["peers"]>1:
            accepted=shortlist(z["value"])
            if len(accepted)==1 and initial["old"][j]==accepted[0][0]:
                known.add(j)
    return known


def trigger(z,p):
    if p["certified"]:
        p.update(protected=True,gain=0.)
        return False
    return paid(z,p)
