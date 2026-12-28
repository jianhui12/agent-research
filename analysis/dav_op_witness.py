"""Post-hoc trace checks. Return no user text or tool arguments."""
from collections import Counter
from pathlib import Path
import json

from dav.op_policy import WRITES,routes
from dav.op_sample import load


def main():
    cat=load(Path("results/external_tau_59a200c"))["retail/train"]
    d=Path("results/dav_live_opH")
    rows=list(map(json.loads,(d/"panel.jsonl").read_text().splitlines()))
    assert len(rows)==20
    out=dict()
    first=Counter()
    events=[]
    loops=[]
    for i,r in enumerate(rows):
        a=r["arms"]
        p=a["v19"]
        q=a["noExit19"]
        x,y=p["hist"],q["hist"]
        at=next((k for k,(s,t) in enumerate(zip(x,y)) if s!=t),None)
        first[x[at][0] if at is not None else ("same" if x==y else "length")]+=1
        if p["y"]!=q["y"]:
            ca,cb=p["calls"],q["calls"]
            dt=dict(position=i,first_divergence=at,
                    first_actor_same_request=ca[1]["request"]==cb[1]["request"],
                    first_actor_same_seed=ca[1]["seed"]==cb[1]["seed"],
                    output_lengths=[ca[1]["output"],cb[1]["output"]])
            for k in ("v19","noExit19"):
                ref=[t for t in cat[r["index"]].actions if t.name in WRITES]
                obs=[v for role,v in a[k]["hist"] if role=="agent" and v["name"] in WRITES]
                dt[k]=dict(diff_fields=[sorted(j for j in t.kwargs if t.kwargs[j]!=b["kwargs"].get(j))
                                        for t,b in zip(ref,obs) if t.name==b["name"]],
                           trace=[t["kind"] for t in a[k]["trace"]])
            events.append(dt)
        tickets=Counter(v["kwargs"]["content"] for role,v in a["v14"]["hist"]
                        if role=="agent" and v["name"]=="respond"
                        and v["kwargs"]["content"].startswith("I have not submitted this request yet."))
        loops.append(max(tickets.values(),default=0))
    out.update(first=first,events=events,most_repetitions=max(loops),repeated_tasks=sum(v>1 for v in loops))
    qs=[.26,.46,.56,.64,.90,.96]
    def go(q,t,m,late,risk):
        direct,review=routes(q,t,m,late,risk)
        return review>direct
    for late in (False,True):
        assert not any(go(q,10,10,late,True)!=go(q,10,10,late,False) for q in qs)
        assert not go(.8,10,10,late,True) and go(.8,10,10,late,False)
        out["late" if late else "early"]=sum(
            go(q,t/10,m,late,True)!=go(q,t/10,m,late,False)
            for q in qs for t in range(201) for m in range(1,19))
    print(json.dumps(out))


if __name__=="__main__":
    main()
