"""One frozen, independent confirmation. No interim scoring."""
from functools import partial
from pathlib import Path
from time import monotonic
import json
from collect_commit import parser, collect
from dav.commit_bank import LEAVES, requests
from dav.commit_eval import load_panel
from dav.evidence_pilot import draw_task, review
from dav import real_pilot as rp

N=64
SEED=10291


def fresh(ep,w):
    start=monotonic()
    tier=(("anchor","easy","leaf")[(ep//2)%3] if ep<48 else ("mid","hard")[(ep//2)%2])
    s,c,meta=draw_task(SEED,ep,tier)
    book=rp.Calls(w,meta["case"])
    rp.fill(s,meta,book)
    initial=book.metrics(book.log)
    order=["none","fast","guard","v77","local"]
    paths={}
    for name in order[ep%5:]+order[:ep%5]:
        mode="guard" if name=="guard" else "off"
        u="fast" if name=="guard" else name
        paths[name]=rp.execute(u,s,c,meta,book,review=partial(review,mode))
    calls=list(book.cache.values())
    record=dict(**meta,calls=calls,online_calls=len(calls))
    panel=requests(record,w)
    extra=[x for p in panel.values() for x in p["requests"].values() if not x["reused"]]
    # Every counterfactual response is frozen before labels are computed.
    truth=rp.answers(s,meta)
    base={u:rp.grade(paths[u][0],c,paths[u][1],truth) for u in order}
    return dict(**record,initial=initial,initial_values=[v["value"] for v in calls[:7]],
                base=base,panel=panel,answers=[truth[k] for k in LEAVES],
                additional=len(extra),online_new=len(calls),
                invalid=sum(x["invalid"] for x in calls+extra),seconds=monotonic()-start)


def main():
    p=parser()
    p.add_argument("--training",required=True)
    p.add_argument("--freeze",required=True,type=Path)
    a=p.parse_args()
    f=json.loads(a.freeze.read_text())
    m,_=load_panel(a.training)
    assert f["seed"]==SEED and f["n"]==N and f["training"]==m["sha256"]
    assert m["mode"]=="dev" and m["digest"]==a.digest and m["image"]==a.image
    collect(a,range(N),N,SEED,m["sha256"],"hold",fresh,f)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
