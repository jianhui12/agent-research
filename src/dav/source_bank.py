"""Generate a finite table of possible calls, with no oracle parent interventions."""
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

from . import real_pilot as rp
from .commit_bank import key, step
from .commit_eval import load_panel
from .evidence_pilot import make_task, draw_task

SIZE = {"smoke":2,"dev":48,"extra":32,"hold":96}
SEED = {"smoke":19101,"dev":10161,"extra":11261,"hold":11291}


def task(kind, ep):
    if not 0 <= ep < SIZE[kind]:
        raise ValueError(ep)
    if kind in ("smoke","dev"):
        return make_task(kind,ep,("anchor","easy","leaf"))
    split = SIZE[kind]*3//4
    tier = ("anchor","easy","leaf")[(ep//2)%3] if ep<split else ("mid","hard")[(ep//2)%2]
    return draw_task(SEED[kind],ep,tier)


def structure(s):
    result=[]
    for i in range(7):
        parents=rp.parents(s,s.current_version_id("D"+str(i)))
        assert len(parents)==int(i>0)
        result.append(int(parents[0].node_id[1:]) if i else None)
    return result


def previous(kind, src, pilot, digest, image):
    m,rows=load_panel(src)
    assert m["mode"]==kind and m["seed"]==SEED[kind] and m["digest"]==digest and m["image"]==image
    base=Path(pilot)
    data=(base/"episodes.jsonl").read_bytes()
    assert sha256(data).hexdigest()==m["source"]
    assert not (base/"errors.jsonl").stat().st_size
    cases=list(map(json.loads,data.splitlines()))
    assert len(rows)==len(cases)==SIZE[kind]
    # Reuse only original version checks with the same prompt and seed. No corrected-input replays.
    records=[]
    for r,old in zip(rows,cases):
        checks={(x["node"],x["prompt"],x["seed"]):x for x in old["calls"]
                if x["role"]=="verify" and x["index"]==1}
        assert r["case"]==old["case"]
        records.append((r["initial_values"],r["initial"],r["panel"],checks))
    return m["sha256"],records


def blind(w,i,x,spec,case):
    name="D"+str(i)
    return step(w,"a",x,spec[1],spec[2],key(case,"a",name))


def build(item,w,kind):
    ep,prior=item
    start=monotonic()
    s,c,meta=task(kind,ep)
    case=meta["case"]
    parent=structure(s)
    specs=[meta["specs"]["D"+str(i)] for i in range(7)]
    if prior is None:
        book=rp.Calls(w,case)
        rp.fill(s,meta,book)
        init=list(book.cache.values())
        values=[r["value"] for r in init]
        metrics=book.metrics(book.log)
        checks,leaves={},{}
    else:
        values,metrics,leaves,checks=prior
        init=[]
    oldx=[specs[0][0]]+[values[j] for j in parent[1:]]
    table=[]
    for i,(p,spec) in enumerate(zip(parent,specs)):
        k="D"+str(i)
        # Paths either keep the original parent or use its staged output.
        inputs=[oldx[i]]
        if p is not None:
            inputs.extend(a["value"] for a in table[p] if a["value"] is not None)
        entries=[]
        for x in dict.fromkeys(inputs):
            if k in leaves and x==oldx[i]:
                raw=leaves[k]["requests"]["a"]
                assert raw["seed"]==key(case,"a",k)
                result=dict(raw,reused=True)
            else:
                result=dict(blind(w,i,x,spec,case),reused=False)
            result.update(x=x,node=i)
            entries.append(result)
        table.append(entries)
    q={}
    for i in range(4):
        if table[i][0]["value"]==values[i]:
            continue
        k="D"+str(i)
        text=rp.prompt("verify",rp.expression(specs[i],[oldx[i]]),values[i])
        seed=key(case,"verify",k,1)
        old=checks.get((k,text,seed))
        resp=old if old is not None else w.infer(text,True,seed)
        q[str(i)]=dict(resp,prompt=text,seed=seed,reused=old is not None)
    extra=[a for entries in table for a in entries if not a["reused"]]
    extra.extend(x for x in q.values() if not x["reused"])
    # The evaluator runs only after every possible request has been issued.
    truth=rp.answers(s,meta)
    return dict(**meta,parent=parent,initial=metrics,initial_log=init,old=values,oldx=oldx,
                table=table,checks=q,truth=[truth["D"+str(i)] for i in range(7)],
                additional=len(extra),online_new=len(init),seconds=monotonic()-start,
                invalid=sum(a["invalid"] for a in extra+init))
