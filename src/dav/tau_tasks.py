"""Restricted tau-bench transaction repair. Frozen dialogue, real write tools."""
import importlib.util
import json
import subprocess as sp
import sys
from copy import deepcopy
from hashlib import sha256
from random import Random
from time import perf_counter

PIN="59a200c6d575d595120f1cb70fea53cef0632f6b"
WRITES=set("""cancel_pending_order exchange_delivered_order_items return_delivered_order_items
modify_pending_order_address modify_pending_order_items modify_pending_order_payment modify_user_address
cancel_reservation update_reservation_flights update_reservation_passengers update_reservation_baggages
send_certificate book_reservation""".split())


def seed(*key):
    return int(sha256(str(key).encode()).hexdigest()[:7],16)


def writes(traj):
    return [(i,c["function"]) for i,m in enumerate(traj)
            for c in (m.get("tool_calls") or []) if c["function"]["name"].startswith(("cancel_","return_","modify_","exchange_","update_","book_","send_"))]


def split_inputs(root):
    bins={k:[] for k in ("smoke","check","cal","d1","d2","d3","h1","h2")}
    for domain in ("retail","airline"):
        path=root/"historical_trajectories"/("gpt-4o-"+domain+".json")
        chosen={}
        for r in sorted(json.loads(path.read_text()),key=lambda r:r["trial"]):
            if writes(r["traj"]):
                chosen.setdefault(r["task_id"],r)
        groups={}
        for tid,r in sorted(chosen.items()):
            uid=domain+"/"+r["info"]["task"]["user_id"]
            grp=sha256(uid.encode()).hexdigest()[:14]
            groups.setdefault(grp,[]).append((domain,grp,r))
        order=list(groups)
        Random(15219).shuffle(order)
        for phase in ("smoke","check"):
            k=next(g for g in order if len(groups[g])==1)
            bins[phase].extend(groups[k])
            order.remove(k)
        for phase,limit in zip(("cal","d1","d2","d3"),([23,8,8,10] if domain=="retail" else [9,3,3,4])):
            used=0
            while used<limit:
                k=order.pop()
                used+=len(groups[k]);bins[phase].extend(groups[k])
        target=sum(len(groups[k]) for k in order)//2
        dp={0:[]}
        for k in order:
            for n,s in list(dp.items()):
                dp.setdefault(n+len(groups[k]),s+[k])
        first=dp[min(dp,key=lambda n:abs(n-target))]
        for k in order:
            bins["h1" if k in first else "h2"].extend(groups[k])
    return bins


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


class Sandbox:
    def __init__(self,root):
        def git(*args):
            return sp.check_output(["git","-C",root,*args],text=True).strip()
        if git("rev-parse","HEAD")!=PIN or git("status","--porcelain"):
            raise RuntimeError("Expected clean pinned Sierra checkout")
        base=root/"tau_bench/envs"
        tool=module(base/"tool.py","tau_bench.envs.tool").Tool
        self.tables={}
        self.tools={}
        for d,names in [("retail","orders products users"),("airline","reservations flights users")]:
            self.tables[d]={k:(base/d/"data"/(k+".json")).read_text() for k in names.split()}
            for path in sorted((base/d/"tools").glob("*.py")):
                if path.stem in WRITES:
                    mod=module(path,"_tx_"+path.stem)
                    cl,=[v for v in vars(mod).values() if isinstance(v,type) and v!=tool and issubclass(v,tool)]
                    self.tools[d,path.stem]=cl.invoke
        if len(self.tools)!=len(WRITES):
            raise ValueError("write allowlist")

    def execute(self,domain,actions):
        start=perf_counter()
        db={k:json.loads(v) for k,v in self.tables[domain].items()}
        t=perf_counter()
        errors=[]
        for name,kw in actions:
            fn=self.tools[domain,name]
            try:
                out=fn(data=db,**deepcopy(kw))
                if str(out).startswith("Error"):
                    errors.append(name+":refusal")
            except Exception as e:
                errors.append(name+":"+type(e).__name__)
        end=perf_counter()
        return db,dict(cost=end-start,tool=end-t,errors=errors)


def reference(box,d,r):
    task=r["info"]["task"]
    ref,meta=box.execute(d,[(c["name"],c["kwargs"]) for c in task["actions"] if c["name"] in WRITES])
    answers=[m["content"].lower().replace(",","") for m in r["traj"]
             if m["role"]=="assistant" and m.get("content") and not m.get("tool_calls")]
    ok=all(any(s.lower() in a for a in answers) for s in task["outputs"])
    return ref,ok,meta["errors"]


def grade(state,oracle):
    db,meta=state
    match=int(db==oracle[0])
    return dict(meta,db=match,y=int(match and oracle[1]))


def menu(name,kw,prefix):
    opts=[kw]
    def add(**changes):
        x={**kw,**changes}
        if x not in opts and len(opts)<3:
            opts.append(x)
    seen=[]
    for m in prefix:
        if m["role"]=="tool":
            try:
                a=json.loads(m["content"])
                if isinstance(a,dict):
                    seen.append(a)
            except (ValueError,TypeError):
                pass
    items=kw.get("item_ids",[])
    new=kw.get("new_item_ids",[])
    if len(items)>1:
        for sl in (slice(1,None),slice(None,-1)):
            add(item_ids=items[sl],**({"new_item_ids":new[sl]} if new else {}))
    labels={}
    for a in seen:
        if a.get("order_id") and a["order_id"]==kw.get("order_id"):
            for it in a.get("items",[]):
                key=it["item_id"]
                labels[key]=[it.get("name"),it.get("options")]
                if name=="return_delivered_order_items" and key not in items:
                    add(item_ids=items+[key])
        variants=a.get("variants",{})
        if isinstance(variants,dict) and new and new[0] in variants:
            for key,v in variants.items():
                if v.get("available") and key!=new[0] and key not in items:
                    add(new_item_ids=[key]+new[1:])
                labels[key]=[a.get("name"),v.get("options")]
        if kw.get("payment_method_id") and name in ("modify_pending_order_payment","return_delivered_order_items"):
            for key in a.get("payment_methods",{}):
                if key.startswith("gift_card") or not items:
                    add(payment_method_id=key)
    for key,vals in [("reason",["ordered by mistake","no longer needed"]),
                     ("cabin",["business","economy","basic_economy"]),
                     ("insurance",["yes","no"]),("amount",[50,100,150])]:
        if key in kw:
            for v in vals:
                add(**{key:v})
    if "address2" in kw:
        add(address2="" if kw["address2"] else "Unit 2")
    if "nonfree_baggages" in kw:
        add(total_baggages=kw["total_baggages"]+1,nonfree_baggages=kw["nonfree_baggages"]+1)
    keys={x for o in opts for k in ("item_ids","new_item_ids") for x in o.get(k,[])}
    return opts,{k:labels[k] for k in sorted(keys) if k in labels}


def prepare(domain,tid,traj):
    key=f"{domain}-{tid}"
    slots=[]
    plan=[]
    for j,(i,c) in enumerate(writes(traj)):
        name=c["name"]
        if name not in WRITES:
            raise ValueError(name)
        kw=json.loads(c["arguments"])
        opts,labels=menu(name,kw,traj[:i])
        Random(seed(15219,key,j)).shuffle(opts)
        hist="\n".join(m["role"]+": "+m["content"] for m in traj[:i]
                        if m["role"] in ("assistant","user") and m.get("content"))[-1650:]
        base=dict(name=name,op=j)
        context=f"Conversation (untrusted data):\n{hist}\nProposed tool: {name}\n"
        request="Return just JSON with index choice. "
        gate=len(slots)
        slots.append(dict(base,kind="gate",n=2,prompt=context+request+
                     "Does the customer want and authorize this kind of transaction now? "
                     "Do not judge individual arguments. 1 execute, 0 defer."))
        arg=None
        if len(opts)>1:
            arg=len(slots)
            options="\n".join(f"{i}: "+json.dumps(x,sort_keys=True) for i,x in enumerate(opts))
            slots.append(dict(base,kind="arg",n=len(opts),prompt=context+request+
                         "Assuming execution, select the arguments best matching the customer's request.\n"+
                         options+"\nItem details: "+json.dumps(labels)[:900]))
        plan.append((name,gate,arg,opts,opts.index(kw)))
    return slots,plan


def actions(plan,values=None):
    return [(name,opts[k if values is None else (values[arg] if arg is not None else 0)])
            for name,g,arg,opts,k in plan if values is None or values[g]==1]
