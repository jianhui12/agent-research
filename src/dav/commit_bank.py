"""Prospective terminal candidates. No reference answers in prompts or features."""
from hashlib import sha256
import json
from time import monotonic

from . import real_pilot as rp
from .ollama_worker import MODEL, decode

LEAVES = ("D4", "D5", "D6")
FIELDS = ("seconds", "input", "output", "value", "invalid", "seed", "prompt")


def key(case, role, node, index=2):
    return int(sha256(f"{case}|{role}|{node}|{index}".encode()).hexdigest()[:7], 16)


def step(worker, route, x, b, c, seed):
    if route == "a":
        fields = ["product", "result"]
        text = (f"Compute {x} * {b} + {c} in exact integers. First record the product of "
                f"{x} and {b} as product. Then add {c} to that product as result. "
                "Return the two JSON fields in order. /no_think")
    elif route == "b":
        fields = ["first_sum", "result"]
        text = (f"Begin with {c}. Add {x} exactly {b} times. Write the running sum after "
                f"one addition as first_sum, then the total after all {b} additions as result. "
                "For one addition the fields are equal. Return JSON in order. /no_think")
    else:
        raise ValueError(route)
    fmt = dict(type="object", properties={f:dict(type="integer") for f in fields},
               required=fields, additionalProperties=False)
    start = monotonic()
    data = worker.api("/api/chat", dict(model=MODEL, stream=False, think=False,
        keep_alive="5m", messages=[dict(role="user", content=text)], format=fmt,
        options=dict(temperature=.45, top_p=.9, seed=seed, num_predict=40, num_ctx=1024)))
    raw = data["message"]["content"]
    val = decode(raw, False)
    return dict(raw=raw, value=val, invalid=int(val is None), seconds=monotonic()-start,
                input=data.get("prompt_eval_count",0), output=data.get("eval_count",0),
                seed=seed, prompt=text, model_s=data["total_duration"]/1e9)


def requests(r, worker):
    # No access to r["diagnostics"], score, correct parents, or evaluator.
    s, _, _ = rp.task(0, r["case"])
    calls = r["calls"][:r["online_calls"]]
    original = {v["node"]:v["value"] for v in calls[:7]}
    index = {(v["node"],v["role"],v["index"],v["prompt"],v["seed"]):v for v in calls}
    result = {}
    for node in LEAVES:
        v = s.current_version_id(node)
        parent, = rp.parents(s,v)
        x = original[parent.node_id]
        _, b, c = r["specs"][node]
        expr = rp.expression(r["specs"][node],[x])
        values = {}
        for role, version, name in (("verify",1,"q"),("retry",2,"r")):
            text = rp.prompt(role,expr,original[node])
            seed = key(r["case"],role,node,version)
            old = index.get((node,role,version,text,seed))
            if old is None:
                rec = worker.infer(text,role=="verify",seed)
                rec.update(prompt=text,seed=seed,reused=False)
            else:
                rec = {k:old[k] for k in FIELDS}
                rec.update(reused=True,origin=old["id"])
            values[name] = rec
        for route in ("a","b"):
            rec = step(worker,route,x,b,c,key(r["case"],route,node))
            rec.update(reused=False)
            values[route] = rec
        result[node] = dict(old=original[node], requests=values)
    return result


def pack(r, worker):
    t = monotonic()
    panel = requests(r,worker)
    extra = [v for d in panel.values() for v in d["requests"].values() if not v["reused"]]
    # Serialise labels separately. Selection only receives features from panel.
    base = {u:r["arms"][u] for u in ("none","fast","guard","v77","local")}
    return dict(case=r["case"],episode=r["episode"],tier=r["tier"],topology=r["topology"],
                initial=r["initial"], initial_values=[x["value"] for x in r["calls"][:7]],
                base=base, panel=panel, answers=[p["oracle"] for p in r["diagnostics"][4:]],
                additional=len(extra), invalid=sum(x["invalid"] for x in extra),
                seconds=monotonic()-t)
